import time, traceback
import uuid # 导入 UUID 库，生成唯一会话 ID

# 导入 MySQL 和 Redis 客户端，管理数据库和缓存
from mysql_qa.core_search import Bm25SoftmaxSearch
# 导入 RAG 系统组件，用于知识库检索和答案生成
from rag_qa.core.vector_store import VectorStore
# 使用新的rag_system代码
from rag_qa.core.rag_system import RAGSystem

from rag_qa.core.llm_provider import get_llm


# 导入配置和日志工具，用于系统配置和日志记录
from base import logger, Config


class IntegratedQASystem:
    def __init__(self):
        # 初始化mysql qa系统核心搜索函数
        self.bm25_search = Bm25SoftmaxSearch()
        # 数据库客户端
        self.mysql_client = self.bm25_search.mysql_client
        self.redis_client = self.bm25_search.redis_client
        # 初始化向量存储检索对象
        self.vector_store = VectorStore()
        # 初始化RAG系统
        self.rag_system = RAGSystem()
        # 大模型对象
        self.llm = get_llm()

    def _init_conversation_table(self):
        """初始化MySQL中的conversations表，用于存储对话历史"""
        self.mysql_client.check_and_reconnect() # 重连
        try:
            # 创建 conversations 表，包含会话 ID、问题、答案和时间戳
            create_table_sql = """
                CREATE TABLE IF NOT EXISTS conversations(
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    session_id VARCHAR(36) NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    timestamp DATETIME NOT NULL,
                    INDEX idx_session_id (session_id)
                ) ENGINE=InnoDB
                """
            # 执行创建表的 SQL 语句 并提交
            self.mysql_client.cur.execute(create_table_sql)
            self.mysql_client.conn.commit()
            logger.info('对话历史表创建成功')
        except Exception:
            logger.exception('对话历史表创建失败')
            raise

    def call_llm(self, prompt):
        """调用llm生成答案，并流式输出
        后续FastAPI调用"""
        try:
            # 构造消息对象
            messages = [
                {'role': 'system', 'content': '你是一个有用的助手'},
                {"role": "user", "content": prompt},  # 用户输入的提示
            ]
            for chunk in self.llm.stream(messages):
                yield chunk.content

        except Exception as e:
            logger.exception('调用LLM生成答案时出错')
            yield f'错误：llm调用失败 {e}'


    def _get_session_history(self, session_id):
        """获取最近5轮会话历史"""
        self.mysql_client.check_and_reconnect() # 重连
        try:
            self.mysql_client.cur.execute(
                "SELECT question, answer FROM conversations "
                "WHERE session_id = %s "
                "ORDER BY timestamp DESC LIMIT 5",
                (session_id,)
            )

            # 将查询结果转换为 [dict]
            history = [
                {'question': row[0], 'answer': row[1]}
                for row in self.mysql_client.cur.fetchall()
            ] # [Q5 Q4 Q3 Q2 Q1]
            return history[::-1] # [Q1 Q2 Q3 Q4 Q5]

        except Exception:
            logger.exception('获取会话历史时出错')
            return []

    def _update_session_history(
            self,
            session_id: str,
            question: str,
            answer: str) -> list:
        """更新会话历史到MySQL，保留并返回最近5轮对话"""
        self.mysql_client.check_and_reconnect() # 重连
        try:
            # 插入新的对话记录
            self.mysql_client.cur.execute("""
                    INSERT INTO conversations (
                        session_id, question, 
                        answer, timestamp
                    )
                    VALUES (%s, %s, %s, NOW())
                """, (session_id, question, answer))
            # 获取更新后的对话历史
            history = self._get_session_history(session_id)
            # 删除超出5轮的旧的会话历史记录
            self.mysql_client.cur.execute("""
                    DELETE FROM conversations
                    WHERE session_id = %s AND id NOT IN (
                        SELECT id FROM (
                            SELECT id
                            FROM conversations
                            WHERE session_id = %s
                            ORDER BY timestamp DESC
                            LIMIT %s
                        ) AS sub
                    )
                """, (session_id, session_id, 5))
            self.mysql_client.conn.commit() # 提交事务
            # TODO 先插再查、删除，最后提交
            #   查询到的结果会不会因为没有提交而查不到最新的插入的数据？
            # 不会！
            # 在同一个连接（同一个事务）里，你自己写进去的数据，你自己一定能看到，哪怕还没 commit。 "存档"（commit）是给别人看的
            logger.info(f'会话{session_id} 历史更新成功')
            # 返回更新后的最新的5轮对话
            return history

        except Exception:
            logger.exception(f'会话{session_id} 历史更新失败')
            # 回滚
            self.mysql_client.conn.rollback()
            raise # 抛出异常

    def _clear_session_history(self, session_id: str) -> bool:
        """清除指定会话历史"""
        self.mysql_client.check_and_reconnect() # 重连
        try:
            # 删除 session_id 对应的会话历史记录
            self.mysql_client.cur.execute(
                "DELETE FROM conversations "
                "WHERE session_id = %s",
                (session_id,)
            )
            self.mysql_client.conn.commit()
            logger.info(f'会话{session_id} 历史清除成功')
            return True # 清除成功
        except Exception:
            logger.exception(f'会话{session_id} 历史清除失败')
            return False # 清除失败


    def query(
        self, query, source_filter=None, session_id=None):
        """查询集成系统，支持对话历史和流式输出
        :param query: 查询问题
        :param source_filter: 学科过滤
        :param session_id: 会话id
        :return:
        """
        start_time = time.time()
        logger.info(f'用户查询: {query}，'
                    f'学科过滤条件: {source_filter}，'
                    f'会话ID: {session_id}')
        # 获取会话历史 如果有session_id正常去mysql查询获取 没有就[]
        session_history = self._get_session_history(session_id) \
            if session_id else []


        # mysql QA
        answer, need_rag = self.bm25_search.search(query)
        # 如果需要RAG系统
        if not need_rag:
            logger.info(f'FQA系统答案长度：{len(answer)}')
            if session_id:
                # 更新会话历史
                self._update_session_history(
                    session_id, query, answer)
            processing_time = time.time() - start_time
            logger.info(f'FQA系统 ➡️ '
                        f'问题：{query}；'
                        f'答案：{answer[:30]}；'
                        f'处理时间：{processing_time:.4f}秒')
            # 一次性返回答案，True表示标记为完整答案
            # 函数中出现yield返回 就不能出现return
            yield answer, True

        # RAG系统
        else:
            logger.info('FQA无可靠答案，切换到RAG系统')
            # 收集完整的答案字符串
            collected_answer = ''
            for chunk in self.rag_system.generate_answer_withhistory(
                query, source_filter, session_history):
                collected_answer += chunk # 累积答案
                # 流式返回答案，False表示标记为非完整答案
                yield chunk, False
            # TODO 缓存答案
            self.redis_client.set_answer(query, collected_answer)

            # 更新会话历史记录
            if session_id:
                self._update_session_history(
                    session_id, query, collected_answer)
            processing_time = time.time() - start_time
            logger.info(f'RAG系统 ➡️ '
                        f'问题：{query}；'
                        f'答案：{collected_answer[:30]}；'
                        f'处理时间：{processing_time:.4f}秒')
            # True表示标记为完整答案
            yield '', True


# todo 系统入口
def main():
    # 创建带记忆功能的 FQA_RAG系统实例
    qa_system = IntegratedQASystem()
    # qa_system._init_conversation_table()
    # exit()
    # 生成唯一会话ID
    session_id = str(uuid.uuid4())
    # 打印欢迎提示语
    print('\n欢迎使用集成问答系统')
    print(f'会话ID：{session_id}')


    while True:
        print('输入查询进行问答，输入 "exit" 退出系统')
        query = input('\n请输入您的问题：').strip()
        if query.lower() == 'exit':
            print('感谢使用，再见！')
            break

        # 获取用户输入的学科标识
        source_filter = input(f"请输入学科类别 "
                              f"({'/'.join(Config.VALID_SOURCES)}) "
                              f"(直接回车默认不过滤): ").strip().lower()
        if source_filter and source_filter not in Config.VALID_SOURCES:
            print(f'无效的学科类别，将使用默认值None(不过滤)')
            source_filter = None
        if source_filter == '':
            source_filter = None
        # 打印答案的提示
        print('\n➡️ 答案 ：', end='', flush=True)
        # 调用系统查询方法，传入问题、学科过滤和会话ID
        for chunk, is_complete in qa_system.query(query,
                                     source_filter,
                                     session_id):
            if chunk:
                print(chunk, end='', flush=True)
            if is_complete:
                print() # 主动强制换行（前边输出答案都不换行！）
                break
        # 展示会话历史
        history = qa_system._get_session_history(session_id)
        print('\n最近对话历史：')
        for idx, entry in enumerate(history, 1):
            # 按顺序打印历史对话记录（序号从1开始而不是0）
            print(f'{idx}. 问题：{entry["question"]}\n '
                  f'回答：{entry["answer"]}')

if __name__ == '__main__':
    """程序入口"""
    main()


    """"""
    # a503d94b-f138-41eb-9b81-76c977de5346







