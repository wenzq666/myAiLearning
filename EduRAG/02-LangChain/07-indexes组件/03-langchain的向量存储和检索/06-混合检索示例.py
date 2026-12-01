import os
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.vectorstores import InMemoryVectorStore
from dotenv import load_dotenv

load_dotenv()
api_key=os.environ.get("AliApiKey")

# 准备原始文档数据
texts = [
    "AI 大模型包括 GPT、文心一言、通义千问",
    "RAG 检索增强生成用于提升大模型知识准确性",
    "BM25 是经典关键词检索算法，向量检索擅长语义匹配"
]
# 构造文档对象
documents = [Document(page_content=text) for text in texts]

# 1. 初始化 BM25 关键词检索器
# BM25 擅长基于词频和逆文档频率进行精确的关键词匹配
bm25 = BM25Retriever.from_texts(texts)
bm25.k = 2  # 设置 BM25 检索返回前 2 个结果

# 2. 初始化内存向量检索器
embedding_model = DashScopeEmbeddings(
    model="text-embedding-v4",
    dashscope_api_key=api_key
)
# 内存向量存储器
vector_store = InMemoryVectorStore(embedding=embedding_model)
# 数据存入内存向量存储器
vector_store.add_documents(documents)
# 向量检索器，并设置返回前 2 个结果
vector_retriever = vector_store.as_retriever(search_kwargs={"k": 2})

# 3. 初始化混合检索器（EnsembleRetriever）
# 融合 BM25（关键词匹配）和向量检索（语义匹配）的结果，实现混合检索
# weights=[0.3, 0.7] 表示最终得分中，BM25 占 30% 权重，向量检索占 70% 权重
ensemble = EnsembleRetriever(
    retrievers=[bm25, vector_retriever],
    weights=[1, 0]
)

# 4. 测试混合检索效果
print("检索结果：")
for doc in ensemble.invoke("RAG与检索算法"):
    print(f"- {doc.page_content}")