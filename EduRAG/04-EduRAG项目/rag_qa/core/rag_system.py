
import time
from rag_qa.core.prompts import RAGPrompts  # 提示模板
from rag_qa.core.query_classifier import QueryClassifier  # 查询分类器(意图识别)
from rag_qa.core.strategy_selector import StrategySelector  # 策略选择器(4种策略)
from rag_qa.core.llm_provider import get_llm  # 统一LLM提供
from rag_qa.core.vector_store import VectorStore  # 向量库混合检索
from base import logger, Config  # 日志和配置


# todo 定义RAGSystem类: 封装RAG系统所需的核心组件(向量库, 大模型, 分类器等...)
class RAGSystem:
    # todo 初始化方法: 创建RAG系统所需的核心组件.
    def __init__(self):
        """初始化RAG系统所需组件
        """
        # 向量库对象
        self.vector_store = VectorStore()
        # 基础提示词模板
        self.rag_prompt = RAGPrompts.rag_prompt()
        # 查询分类器: 用于判断用户查询是 "通用知识" 还是 "专业咨询"
        self.query_classifier = QueryClassifier(
            new_model_path=Config.BERT_QUERY_PATH)
        # 检索策略选择器: 用于根据用户查询选择最合适的检索策略
        # 直接检索, 子查询检索, HyDE检索, 回溯检索
        self.strategy_selector = StrategySelector()
        # 大模型对象，用于:
        #   生成简化问题 子查询问题 假设答案 直接回答
        self.llm = get_llm()


    # todo 直接检索策略实现：向量库检索→[Document]
    def _retrieve_directly(self, query, source_filter):
        """直接检索: 用用户查询调用向量库的hybrid_search_with_rerank混合检索, 返回结果
        :param query: 用户的原始查询文本
        :param source_filter: 检索来源过滤条件, 例如'ai'→表示只检索和AI学科相关的文档.
        : return"""

        logger.info(f"直接检索: {query}")
        try:
            # 检索向量库, 返回 [Document]
            docs = self.vector_store.hybrid_search_with_rerank(
                query, # 用户问题
                source_filter=source_filter # 学科标识 用于过滤
            )
            logger.info(f"检索文档的数量: {len(docs)}")
            return docs
        except Exception:
            logger.exception(f'直接检索失败: {query}')
            return [] # 检索失败就降级

    def _test_RETRIEVE_DIRECTLY(
            self,
            query="如何使用Milvus进行分布式部署?",
            source_filter="ai"
    ):
        print('测试 ➡️ 直接检索策略：')
        ret = self._retrieve_directly(
            query=query, source_filter=source_filter)
        print(ret)


    # todo 回溯检索策略实现：提示词→大模型→简化后的问题→向量库混合检索→[Document]
    def _retrieve_backtracking(self, query, source_filter):
        """使用【回溯问题】提示词模板，向大模型提问，简化问题，再用简化的问题检索文档
        :param query: 用户的原始查询文本
        :param source_filter: 检索来源过滤条件, 例如'ai'→表示只检索和AI学科相关的文档.
        :return: list[Document]
        """
        logger.info(f"回溯检索: {query}")
        # 提示词模板 → 完整提示词 → 模型输入
        prompt = RAGPrompts.backtracking_prompt().format(
            query=query)

        try:
            # 传入完整提示词 调用大模型生成简化后的新问题
            # 通过content属性拿出新问题，并去掉首尾空格
            new_query = self.llm.invoke(
                prompt).content.strip()

            logger.info(f'简化后的问题: {new_query}')

            # 简化后的问题 检索向量库, 返回 [Document]
            docs = self.vector_store.hybrid_search_with_rerank(
                query=new_query, # 新问题
                source_filter=source_filter
            )
            logger.info(f'检索文档的数量: {len(docs)}')
            return docs

        except Exception:
            logger.exception(f'回溯检索失败: {query}')
            return []

    def _test_RETRIEVE_BACKTRACKING(
            self,
            query="如何使用Milvus进行分布式部署?",
            source_filter="ai"
        ):
        print('测试 ➡️ 回溯问题策略：')
        ret = self._retrieve_backtracking(
            query=query, source_filter=source_filter)
        print(ret)


    # todo 子查询检索策略实现：提示词→大模型→多个子问题→向量库混合检索→去重→[Document]
    def _retrieve_subqueries(self, query, source_filter):
        """使用【子查询检索】提示词模板，向大模型提问，获取多个子问题
            分别向量检索后，合并去重、返回
        :param query: 用户的原始查询文本
        :param source_filter: 检索来源过滤条件, 'ai' → 只检索AI学科相关文档
        :return: list[Document]
        """
        logger.info(f"子查询检索: {query}")
        # 构造提示词
        prompt = RAGPrompts.subquery_prompt().format(
            query=query)
        try:
            # 返回多个子问题
            new_querys = self.llm.invoke(prompt).content.strip()
            # 构造子问题列表
            new_querys = [
                q.strip() for q in new_querys.split('\n')]
            logger.info(f'多个子问题: {new_querys}')

            # 生成子问题失败
            if not new_querys:
                logger.error(f'子查询生成无效，原问题：{query}')
                # 这里除了降级返回空list以外 其他处理的方式：
                # 1. 继续执行原问题的直接检索
                # 2. 将原问题作为第一个子问题进行检索
                return []


            # 遍历子问题，分别检索向量库
            all_docs = [] # 存所有子问题的检索结果
            for query in new_querys:
                docs = self.vector_store.hybrid_search_with_rerank(
                    query=query,
                    source_filter=source_filter
                )
                logger.info(f'检索文档的数量: {len(docs)}')
                # docs是list类型，extend方法可以将list合并到all_docs中
                all_docs.extend(docs)
            logger.info(f'所有子查询完成，共计{len(all_docs)}条文档')

            # 去重：基于文档内容(字典的key唯一)进行去重
            unique_docs_dict = {
                doc.page_content: doc
                for doc in all_docs
            }
            # 去重后的文档列表
            unique_docs = list(unique_docs_dict.values())
            # 返回去重后的文档列表
            logger.info(f'去重后的文档数量: {len(unique_docs)}')
            logger.info(f'文档: {unique_docs}')

            return unique_docs

        except Exception:
            logger.exception(f'子查询检索失败: {query}')
            return []


    def _test_RETRIEVE_SUBQUERIES(self):
        print('测试 ➡️ 子查询策略：')
        self._retrieve_subqueries(
            query="我有1个包含100亿条记录的数据集, 想把它存储到Milvus中进行查询, OK吗?",
            source_filter="ai"
        )


    # todo HyDE检索策略实现：提示词→大模型→假设的答案→向量库混合检索→[Document]
    def _retrieve_hyde(self, query, source_filter):
        """使用【HyDE策略(生成假设答案, 用假设答案检索文档)】提示词模板，向大模型提问
            用大模型回答再去混合检索文档
        :param query: 用户的原始查询文本
        :param source_filter: 检索来源过滤条件, 例如: 'ai' -> 表示只检索和AI学科相关的文档.
        :return: list[Document]
        """
        logger.info(f'hyde检索: {query}')
        # 提示词
        prompt = RAGPrompts.hyde_prompt().format(
            query=query)

        try:
            # 调用大模型 先生成答案（拿着答案再去检索）
            hyde_answer = self.llm.invoke(
                prompt).content.strip()
            logger.info(f'hyde答案: {hyde_answer}')

            # 检索
            docs = self.vector_store.hybrid_search_with_rerank(
                query=hyde_answer, # 假设答案
                source_filter=source_filter
            )
            logger.info(f'检索文档的数量: {len(docs)}')
            return docs # 返回

        except Exception:
            logger.exception(f'hyde检索失败: {query}')
            return []

    def _test_RETRIEVE_HYDE(self):
        print('测试 ➡️ HyDE策略：')
        self._retrieve_hyde(
            query="人工智能在教育领域的应用有哪些具体方向?",
            source_filter="ai"
        )


    # todo 💡【检索统一入口】根据策略进行向量检索：获取策略→调用相应策略检索函数→[Document]
    def _retrieve_entry(
            self,
            query,
            source_filter=None,
            strategy=None
        ):
        """检索策略执行的 统一入口
        根据检索策略调用对应的检索方法，返回[Document]
        :param query: 用户的查询文本.
        :param source_filter: 检索来源过滤条件.
        :param strategy: None|直接检索|回溯问题检索|子查询检索|假设问题检索
        :return: list[Document] 最终上下文文档列表
        """
        # 若未指定检索策略，就自动选择检索策略
        if not strategy:
            strategy = self.strategy_selector.select_strategy(
                query)
            logger.info(f'检索策略: {strategy}')

        # 根据检索策略，执行相应的函数，获取获选文档
        if strategy == '回溯问题检索':
            ranked_docs = self._retrieve_backtracking(
                query, source_filter)
        elif strategy == '子查询检索':
            ranked_docs = self._retrieve_subqueries(
                query, source_filter)
        elif strategy == '假设问题检索':
            ranked_docs = self._retrieve_hyde(
                query, source_filter)
        else: # 剩余都是直接检索
            ranked_docs = self._retrieve_directly(
                query, source_filter)
        logger.info(f'检索策略: {strategy}，'
                    f'检索文档数量: {len(ranked_docs)}')

        # 只获取m个文档
        final_ranked_docs = ranked_docs[:Config.CANDIDATE_M]
        logger.info(f'检索到的文档: {final_ranked_docs}')
        return final_ranked_docs

    def _test_RETRIEVE_ENTRY(self):
        print('测试 ➡️ 检索并合并:')
        self._retrieve_entry(
            query="AI就业方向?",
            source_filter="ai",
            # strategy=None|直接检索|回溯问题检索|子查询检索|假设问题检索
        )


    # todo 💡【RAG对外接口】处理用户查询, 生成最终答案(整合分类, 检索, 生成全流程)
    def generate_answer(self, query, source_filter=None):
        """ RAG系统对外核心接口:
            接收用户查询, 完成 "查询分类→策略选择→文档检索→答案生成" 全流程
        :param query: 用户的原始查询文本, 例如: "地球为什么圆的?"
        :param source_filter: 检索来源过滤条件, 仅对"专业咨询"生效
            ai→只检索AI学科的相关文档, java→只检索java学科的相关文档...
        :return: 生成的最终答案
        """
        logger.info(f'用户查询: {query}，'
                    f'学科过滤条件: {source_filter}')
        start_time = time.time() # 记录开始时间，最后记录耗时
        # 意图识别 查询分类 ，返回：通用知识 or 专业咨询
        query_category = self.query_classifier.predict_category(query)

        # 通用知识 直接调用大模型 返回答案
        if query_category == '通用知识':
            logger.info(f'问题：{query}；'
                        f'查询分类: 通用知识，直接调用大模型')
            prompt_input = self.rag_prompt.format(
                question=query, # 用户原始提问
                context='', # 通用知识 没有文档
                phone=Config.CUSTOMER_SERVICE_PHONE, # 客服电话
            )
            try:
                answer = self.llm.invoke(
                    prompt_input).content.strip()
            except Exception:
                logger.exception(f'通用知识-大模型生成答案异常，'
                                 f'问题：{query}')
                answer = f'抱歉, 处理您的通用知识问题时出错, 请联系人工客服: {Config.CUSTOMER_SERVICE_PHONE}'
            # 整个耗时
            processing_time = time.time() - start_time
            logger.info(f'问题：{query}；'
                        f'查询分类: 通用知识，直接调用大模型，'
                        f'答案: {answer}'
                        f'耗时: {processing_time:.4f}秒')
            return answer

        # 专业咨询 调用检索并合并（包含了检索策略的选择） 返回答案
        logger.info("查询为<<专业咨询>>, 执行完整RAG流程")
        context_docs = self._retrieve_entry(
            query, source_filter) # 获取文档 [Document]
        # 构造上下文 [Document] → str
        if context_docs:
            # [Document] → [str]
            context_list = [doc.page_content for doc in context_docs]
            # [str] → str
            context = '\n\n'.join(context_list)
            logger.info(f'上下文文档数量: {len(context_docs)}')
        else: # 如果context_docs是[]空列表
            context = ''
            logger.warn(f'没有找到相关文档，返回空字符串')

        # 构造提示词
        prompt = self.rag_prompt.format(
            question=query, # 用户原始提问
            context=context, # 上下文文档
            phone=Config.CUSTOMER_SERVICE_PHONE, # 客服电话
        )
        logger.info(f'提示词: {prompt}')
        # 大模型生成答案
        try:
            answer = self.llm.invoke(prompt).content.strip()
        except Exception:
            logger.exception(f'专业咨询-大模型生成答案异常，'
                             f'问题：{query}')
            answer = (f'抱歉, 处理您的专业咨询问题时出错, '
                      f'请联系人工客服: {Config.CUSTOMER_SERVICE_PHONE}')

        # 计算耗时 并返回最终的结果
        processing_time = time.time() - start_time
        logger.info(f'问题：{query}；'
                    f'查询分类: 专业咨询，调用检索并合并，'
                    f'答案: {answer}'
                    f'耗时: {processing_time:.4f}秒')
        return answer

    def _test_GENERATE_ANSWER(self):
        print('测试 ➡️ RAG主逻辑:')
        answer = self.generate_answer(
            query="黑马AI课程大纲有哪些主要内容?",
            source_filter='ai'
        )
        print(answer)


    # TODO 增加：💡【RAG核心流程（带历史会话）】对外接口
    def generate_answer_withhistory(self,
                                    query,
                                    source_filter=None,
                                    history=None):
        """ 【新】RAG系统对外核心接口:
            接收用户查询, 完成 "查询分类→策略选择→文档检索→答案生成" 全流程
        :param query: 用户的原始查询文本, 例如: "地球为什么圆的?"
        :param source_filter: 检索来源过滤条件, 仅对"专业咨询"生效
            ai→只检索AI学科的相关文档, java→只检索java学科的相关文档...
        :param history: 用户和机器人的对话历史，用于生成提示词
        """
        logger.info(f'用户查询: {query}，'
                    f'学科过滤条件: {source_filter}')
        start_time = time.time() # 记录开始时间，最后记录耗时

        '''TODO 处理history历史对话'''
        history_context = '' # 历史对话内容
        # 检查历史参数的类型：不是None且不是列表 说明历史参数类型错误
        if history is not None and not isinstance(history, list):
            logger.warning(f'历史参数类型错误: {type(history)}，'
                           f'忽略历史消息')
            history = []
        # 获取最近5轮对话 并 拼接字符串
        if history:
            # history[-5:] 表示列表中最后的5个元素
            history_list = [f'Q:{h["question"]}\nA:{h["answer"]}'
                       for h in history[-5:]]
            # TODO 历史对话内容拼接字符串
            history_context = '\n'.join(history_list)
            '''history = [
                {"question": "1+1等于几", "answer": "等于2"},
                {"question": "什么是RAG", "answer": "检索增强生成"}
            ] 
            ➡️ 
            history_list = [
                'Q:1+1等于几\nA:等于2', 
                'Q:什么是RAG\nA:检索增强生成'
                ]
            ➡️
            history_context = """
            Q:1+1等于几
            A:等于2
            Q:什么是RAG
            A:检索增强生成"""
            '''
            logger.info(f'历史对话内容: {history_context[:30]}')

        # todo 使用带历史会话的提示词模板
        prompt = RAGPrompts.rag_prompt_withhistory()

        # todo 意图识别（判断问题的类型）
        query_category = self.query_classifier.predict_category(query)
        # 通用知识路线
        if query_category == '通用知识':
            logger.info(f'问题：{query}；'
                        f'查询分类: 通用知识，直接调用大模型')
            # 完整提示词
            prompt_input = prompt.format(
                question=query, # 用户原始提问
                context='', # 通用知识 没有文档
                phone=Config.CUSTOMER_SERVICE_PHONE, # 客服电话
                history=history_context # 历史会话字符串
            )

            try:
                # 调用大模型生成答案 流式返回
                answer = '' # 累积存储完整的答案
                for chunk in self.llm.stream(prompt_input):
                    answer += chunk.content # 累加答案
                    yield chunk.content
                processing_time = time.time() - start_time
                logger.info(f'问题：{query}；'
                            f'查询分类: 通用知识，直接调用大模型，'
                            f'答案: {answer[:30]}'
                            f'耗时: {processing_time:.4f}秒')
            except Exception:
                logger.exception(f'通用知识-大模型生成答案异常，'
                                 f'问题：{query}')
                yield (f'抱歉, 处理您的通用知识问题时出错, '
                       f'请联系人工客服: '
                       f'{Config.CUSTOMER_SERVICE_PHONE}')

        # 专业咨询路线
        else:
            logger.info(f'问题：{query}；'
                        f'查询分类: 专业咨询，RAG流程开始...')
            # 获取 检索策略
            strategy = self.strategy_selector.select_strategy(query)
            if history:
                # 将历史对话所有问题和当前问题拼接成字符串
                history_questions = '\n\n'.join([h['question'] for h in history])
                # TODO 目的是检索增强
                retrieve_query = f"{history_questions}\n\n{query}"
            else: # 如果没有历史对话 直接使用当前问题
                retrieve_query = query

            # 用(历史问题+)当前问题 去向量库检索文档
            context_docs = self._retrieve_entry(
                retrieve_query, # (历史问题+)当前问题
                source_filter, # 学科表示 ai/java/....
                strategy # 具体的检索策略
            )

            # 构建上下文文本 🔙 将文档的page_content属性拼接位字符串
            if context_docs:
                context = '\n\n'.join([
                    doc.page_content for doc in context_docs
                ])
                logger.info(f'上下文文档长度: {len(context_docs)}')
            else: # 如果context_docs是[]空列表
                context = ''
                logger.warning(f'没有找到相关文档，返回空字符串')

            # 构造提示词
            prompt_input = prompt.format(
                question=query, # 用户原始提问
                context=context, # 向量库检索到的文档构成的字符串
                phone=Config.CUSTOMER_SERVICE_PHONE, # 客服电话
                history=history_context # 历史会话字符串
            )

            try:
                # 调用大模型生成答案 流式返回
                answer = '' # 累积存储完整的答案
                for chunk in self.llm.stream(prompt_input):
                    answer += chunk.content # 累加答案
                    yield chunk.content
                processing_time = time.time() - start_time
                logger.info(f'问题：{query}；'
                            f'查询分类: 专业咨询，调用RAG'
                            f'答案: {answer[:30]}'
                            f'耗时: {processing_time:.4f}秒')
            except Exception:
                logger.exception(f'专业咨询-大模型生成答案异常，'
                                 f'问题：{query}')
                yield (f'抱歉, 处理您的专业咨询问题时出错, '
                       f'请联系人工客服: '
                       f'{Config.CUSTOMER_SERVICE_PHONE}')


    def _test_GENERATE_ANSWER_WITHHISTORY(
            self,
            query=None,
            source_filter='ai',
            history=None
        ):
        print('测试 ➡️ 生成答案:')
        query1 = "课程中都有哪些项目？"
        answer1 = self.generate_answer(query1, source_filter)
        history = [
            {'question': query1, 'answer': answer1}
        ]
        print(f'history: {history}')

        query2 = "最后一章中有哪些？"
        answer_gen = self.generate_answer_withhistory(query2, source_filter, history)
        answer2 = "".join(list(answer_gen))
        history = [
            {'question': query1, 'answer': answer1},
            {'question': query2, 'answer': answer2}
        ]
        print(f'history: {history}')

        query3 = "详细说说"
        answer_gen = self.generate_answer_withhistory(query3, source_filter, history)
        answer3 = "".join(list(answer_gen))
        history = [
            {'question': query1, 'answer': answer1},
            {'question': query2, 'answer': answer2},
            {'question': query3, 'answer': answer3}
        ]
        print(f'history: {history}')



if __name__ == '__main__':
    rag_system = RAGSystem()

    # rag_system._test_RETRIEVE_DIRECTLY()  # 直接检索
    # rag_system._test_RETRIEVE_BACKTRACKING() # 回溯检索
    # rag_system._test_RETRIEVE_SUBQUERIES() # 子查询检索
    # rag_system._test_RETRIEVE_HYDE() # 测试HyDE检索
    # rag_system._test_RETRIEVE_ENTRY() # 测试检索统一入口

    # rag_system._test_GENERATE_ANSWER() # 测试RAG核心流程


    # 测试带记忆的流式生成答案
    rag_system._test_GENERATE_ANSWER_WITHHISTORY()
















