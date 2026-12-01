from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
import jieba

# 1. 构造数据
docs = [
    Document(page_content="量子计算是一种基于量子力学的计算范式。"),
    Document(page_content="人工智能是模拟人类智能的技术。"),
    Document(page_content="深度学习是人工智能的一个子集，通过神经网络进行学习。"),
    Document(page_content="量子纠缠是量子力学中一种奇特的现象，爱因斯坦称之为鬼魅般的超距作用。"),
    Document(page_content="机器学习通过算法解析数据，从中学习，然后对世界上的某些事情做出决定。")
]

# 2. todo 关键步骤：jieba分词预处理
def chinese_tokenizer(text):
    # jieba.lcut函数 会把句子切分成词语列表，并过滤掉无意义的单字或空格
    return [word
            for word in jieba.lcut(text)
            if len(word.strip()) > 0]

# 3. 创建BM25Retriever对象
retriever = BM25Retriever.from_documents(
    docs,
    # todo 关键：指定中文分词器函数
    preprocess_func=chinese_tokenizer
)
retriever.k = 1 # 搜索结果数量top_k

# 4. 严格匹配 量子计算 4个字，返回有这个关键字的文档列表
results = retriever.invoke("量子计算")
print(results)