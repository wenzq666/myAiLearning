# 1. rank_bm25 三方包
from rank_bm25 import BM25Okapi
import numpy as np

# 2. 准备我们的文档库（随便你改）
documents = [
    "小猫在院子里开心地玩耍",
    "小猫今天吃了猫粮，然后睡了一天",
    "我喜欢小狗，小狗很可爱",
    "今天天气很好，适合出去玩",
    "小猫和小狗都是人类的好朋友"
]

# 3. 分词（中文按字切，英文按空格切都行）
# 这里简单用列表拆分
# 真实场景 jieba分词+BM25+Softmax归一化 准确度贼高
tokenized_docs = [list(doc) for doc in documents]  # 中文逐字拆分

# 4. 初始化 BM25 模型
bm25 = BM25Okapi(tokenized_docs)

# 5. 输入你要搜索的词
query = "小猫 玩耍"
tokenized_query = list(query)  # 查询也拆分

# 6. 计算每篇文档的 BM25 分数
scores = bm25.get_scores(tokenized_query)

# 7. 输出结果
print("每篇文档的 BM25 分数：")
for i, score in enumerate(scores):
    print(f"文档{i + 1}：{documents[i]} → 分数：{score:.4f}")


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


"""输出：
输入的查询词： 小猫 玩耍
每篇文档的 BM25 分数：
文档1：小猫在院子里开心地玩耍 → 分数：1.9697
文档2：小猫今天吃了猫粮，然后睡了一天 → 分数：0.4893
文档3：我喜欢小狗，小狗很可爱 → 分数：0.3221
文档4：今天天气很好，适合出去玩 → 分数：0.3414
文档5：小猫和小狗都是人类的好朋友 → 分数：0.5183
"""

if __name__ == '__main__':
    _test_SOFTMAX(scores)