import numpy as np
from rank_bm25 import BM25Okapi
# TODO 从项目根路径开始导包！
from mysql_qa.utils.mysql_client import MysqlClient
from mysql_qa.utils.redis_client import RedisClient
from mysql_qa.utils.preprocess import preprocess_text
from base import logger


class Bm25SoftmaxSearch:
    """核心搜索"""

    def __init__(
            self,
            mysql_client=MysqlClient(),
            redis_client=RedisClient()
    ):
        self.mysql_client = mysql_client
        self.redis_client = redis_client

        # 原始问题列表 [问题1, 问题2,...]
        self.original_questions = None
        # 分词后的问题列表 [[词1，词2...], [词1, 词2...]...]
        self.tokenized_questions = None
        # bm25模型
        self.bm25 = None
        # TODO 加载数据
        self._load_data()

    def _load_data(self):
        """ 构造bm25对象，加载数据到内存中：
        1. 判断redis中是否有数据，两key但凡有一个没数据
            就从mysql中读取数据
                mysql没数据就终止函数
                有数据就缓存到redis中
        2. 构造bm25对象"""

        # redis中 问题列表 的key名 [问题1, 问题2,...]
        original_key = 'qa_original_questions'
        # redis中 问题分词列表 的key名 [[词1,词2,..],...]
        tokenized_key = 'qa_tokenized_questions'  # 问题分词之后的key

        # 从redis中获取所有问题构成的列表
        self.original_questions = self.redis_client.get_data(original_key)
        # 从redis中获取所有问题分词列表
        self.tokenized_questions = self.redis_client.get_data(tokenized_key)

        # 两个key取出但凡有一个数据为空，就从mysql中获取数据
        if not self.original_questions or not self.tokenized_questions:
            self.original_questions = [
                question_str
                for (question_str,)
                in self.mysql_client.fetch_all_questions()
            ]  # [(问题1str), (问题2str), ...]
            # 💡调试：看一下 问题列表 的情况
            print(len(self.original_questions),
                  self.original_questions[0])

        # 如果mysql中没有数据，就终止函数
        if not self.original_questions:
            logger.error(f"❌️ 没有原始问题数据，请先插入数据！")
            return

        # 如果分词列表为空，就重新对问题进行分词、构造分词列表
        if not self.tokenized_questions:
            # 👉构造问题分词列表 [[词1，词2...], [词1, 词2...]...]
            self.tokenized_questions = [
                preprocess_text(q, is_generator=False)
                for q in self.original_questions
            ]

        # 问题列表 和 问题分词列表 都缓存到redis中
        self.redis_client.set_data(original_key, self.original_questions)
        self.redis_client.set_data(tokenized_key, self.tokenized_questions)
        logger.info(f"✅ 缓存问题数据成功：{len(self.original_questions)}")

        # 构造bm25对象
        self.bm25 = BM25Okapi(self.tokenized_questions)
        logger.info(f"✅ 构造BM25模型成功")

    @staticmethod
    def _test_LOAD_DATA(question):
        # 测试 _load_data函数
        bm25search_obj = Bm25SoftmaxSearch()
        print("🔍数据查询功能 检查开始")
        print("query:", question)
        print("redis:", bm25search_obj.redis_client.get_answer(question))
        print("mysql:", bm25search_obj.mysql_client.fetch_answer(question))
        print("🔍数据查询功能 检查结束")
        print("🔍检查 问题列表 和 问题分词列表 中的第一条数据")
        print(bm25search_obj.original_questions[0])
        print('分词：', bm25search_obj.tokenized_questions[0])

    # todo softmax
    def _softmax(self, scores):
        exp_scores = np.exp(scores - np.max(scores))
        return exp_scores / np.sum(exp_scores)

    @staticmethod  # softmax演示函数
    def _test_SOFTMAX(scores):
        # todo 步骤拆解：SOFTMAX的原理
        print('演示➡️ softmax的过程')
        print("原始分数 scores：", scores)

        max_score = np.max(scores)
        print("最大值 np.max：", max_score)

        scores_shifted = scores - max_score
        print("减去最大值后：", scores_shifted)

        exp_scores = np.exp(scores_shifted)  # e的多少次方
        print("指数 np.exp 后：", exp_scores)

        sum_exp = np.sum(exp_scores)
        print("指数总和：", sum_exp)

        result = exp_scores / sum_exp
        print("最终 softmax 概率：", result)
        print("概率总和：", np.sum(result))
        return result

    @staticmethod  # 演示函数
    def _test_SCORES_MAX(scores=[1000, 1001, 1002]):
        # todo 计算爆炸的演示
        # （减去最大值的作用：防止计算爆炸）
        # 计算 e^1000, e^1001, e^1002 ==> [inf inf inf]
        print('演示➡️ 计算爆炸的结果')
        print(np.exp(scores))

    # todo 检索
    def search(self, query, threshold=0.85):
        """
        参数 query : 问题字符串
        参数 threshold=0.85 : 设置的相似度阈值
            >=0.85 相似度极高，判定命中
        """

        if not query or not isinstance(query, str):
            logger.error(f"❌️ 请输入有效的问题！")
            return None, False  # False 是后续不调用RAG的信号

        # redis中获取问题答案
        cached_answer = self.redis_client.get_answer(query)
        if cached_answer:
            logger.info(f"✅ 获取问题答案成功：{cached_answer}")
            return cached_answer, False

        # 如果redis缓存中没有答案，就从mysql中获取答案
        try:
            # 1. 提问的问题进行分词
            query_tokens = preprocess_text(query, is_generator=False)
            # 2. 计算得分：所有问题的相关性得分
            scores = self.bm25.get_scores(query_tokens)
            # 3. softmax算法对bm25得分进行归一化
            softmax_scores = self._softmax(scores)
            # 4. 获取得分最高的问题索引，基于索引获取问题
            best_idx = softmax_scores.argmax()  # 数组→最大值的索引
            best_score = softmax_scores[best_idx]
            logger.info(f"✅ 问题: {query}, 最高分：{best_score}")

            # 5. 判断最高分是否超过阈值0.85
            if best_score >= threshold:
                # 5.1. 获取最高分对应的原始问题完整文本
                original_question = self.original_questions[best_idx]
                # 5.2. 从redis中获取问题对应的答案
                redis_result = self.redis_client.get_answer(original_question)
                # 5.3. 如果redis有答案
                if redis_result:
                    answer = redis_result  # 答案
                    logger.info(f"✅ 从redis中查询成功，答案长度：{len(answer)}")
                else:
                    # 5.4. 如果redis中没有答案，就从mysql中获取答案
                    answer = self.mysql_client.fetch_answer(original_question)
                    logger.info(f"✅ 从mysql中查询成功，答案长度：{len(answer)}")

                if answer:  # 确保有答案才缓存
                    # 5.5. 缓存答案
                    # 原始问题和答案的映射 存入缓存
                    self.redis_client.set_answer(original_question, answer)
                    # 用户提问和答案的映射 存入缓存
                    self.redis_client.set_answer(query, answer)
                    logger.info(f"✅ 缓存答案成功：{original_question}")

                return answer, False  # 返回答案，同时不调用RAG

            # todo 6. 最高分低于超过阈值0.85, 返回 None, True
            logger.info(f"💡 没有可靠答案，softmax相似度最高分：{best_score:.3f}")
            return None, True  # 无答案，True表示后续调用RAG

        except Exception as e:
            logger.exception(f"❌ 获取答案失败")
            return None, True  # 失败，True表示后续调用RAG


if __name__ == '__main__':
    import random

    # print('测试➡️ _load_data 加载数据')
    # q_list = [
    #     '关联子查询的执行顺序是什么', '归一化算法问题',
    #     'os.path.dirname() 方法有什么作用？',
    #     '函数和类区别', '什么是张量'
    # ]
    # q = random.choice(q_list)
    # Bm25SoftmaxSearch._test_LOAD_DATA(q)

    # Bm25SoftmaxSearch._test_SOFTMAX([-2, -1, 0])

    # print('演示➡️ 计算爆炸的结果')
    # Bm25SoftmaxSearch._test_SCORES_MAX([1000, 1001, 1002])

    print('测试➡️ search核心逻辑')
    q_list = [
        '子查询的执行顺序是什么', '算法问题：归一化',
        'os.path.dirname()',
        '类和函数区别', '张量是什么'
    ]
    q = random.choice(q_list)
    print("q--->", q)
    result = Bm25SoftmaxSearch().search(q)
    print('result--->', result)
