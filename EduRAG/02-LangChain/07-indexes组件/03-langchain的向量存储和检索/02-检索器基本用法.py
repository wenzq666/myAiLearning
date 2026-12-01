import os
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()
api_key=os.environ.get("AliApiKey")

# 嵌入模型
embedding_model = DashScopeEmbeddings(
    model="text-embedding-v4",
    dashscope_api_key=api_key
)
# 向量存储器对象
vector_store = Chroma(
    persist_directory='./chroma_db',
    embedding_function=embedding_model
)

# 使用as_retriever方法返回Retriever对象
retriever = vector_store.as_retriever()

# 向量检索器对象
retriever = vector_store.as_retriever(
    # 可选 "similarity"|"mmr"|"similarity_score_threshold"
    # similarity 查询匹配，最多返回k个，用于事实性问题回答
    # mmr 平衡回答的相关性与多样性，最多返回k个，用于生成综合性报告、探索
    # similarity_score_threshold 高精度筛选，不一定返回多少个结果
    search_type="similarity",

    search_kwargs={
        "k": 1,  # 返回结果的最大数量

        # todo 元数据过滤，只会检索满足条件的文档。
        # "filter": {"source": "传智教育"},
        # "filter": {"source": "黑马程序员"},

        # todo 相似度阈值参数 score_threshold
        # 低于相似度阈值的都丢弃
        # 相似度在 0 到 1 之间，越接近 1 代表越相似
        # 仅当search_type="similarity_score_threshold"时有效
        # "score_threshold": 0.7,

        # todo 多样性参数 lambda_mult
        # 接近 0 则更强调和查询的相关性
        # 接近 1 则更强调结果之间的差异性
        # 仅MMR搜索有效(控制多样性)
        # "lambda_mult": 0.25
    }
)

# 查询语句
query = "如何写代码？"
# 向量数据库直接查询
result = vector_store.similarity_search(query=query, k=2)
print(result)

# 检索器对象调用 invoke方法
result_list = retriever.invoke(query)
for result in result_list:
    print(result.id, result.page_content)