import os
from langchain_community.embeddings import DashScopeEmbeddings
from pymilvus import MilvusClient
from dotenv import load_dotenv


load_dotenv()
api_key=os.environ.get("AliApiKey")

# 1. 初始化 Milvus 客户端和 Embedding 模型
client = MilvusClient(uri="http://192.168.88.128:19530")
client.use_database('my_study') # 使用数据库
COLLECTION_NAME = 'LangChainCollection'

# 阿里云的text-embedding-v4模型，自动进行归一化
model = DashScopeEmbeddings(
    dashscope_api_key=api_key,
    model="text-embedding-v4" # 默认1024维
)


from pymilvus import AnnSearchRequest, RRFRanker, WeightedRanker

query_text = "宇航员在外星球生存"
print(f"Query: {query_text}")
query_vector = model.embed_documents([query_text])[0]
expr='release_year != 2015' # 过滤条件

# 构建第一路：稠密向量语义检索请求对象
query_vector_req = AnnSearchRequest(
    data=[query_vector], # 传入查询向量
    anns_field="dense_vector", # 指定向量字段
    param={'metric_type': 'IP'}, # 指定这一路检索相似度的度量方式
    limit=10,
    expr=expr
)

# 构建第二路：稀疏向量(BM25)关键词检索请求对象
query_text_req = AnnSearchRequest(
    data=[query_text], # 查询文本！
    anns_field='sparse_vector', # 指定向量字段
    param={'metric_type': 'BM25'}, # 基于BM25进行检索
    limit=10,
    expr=expr
)

# --- 场景 A：使用 RRFRanker (排名融合) ---
print("\n=== RRFRanker 搜索结果 ===")
rrf_results = client.hybrid_search(
    collection_name=COLLECTION_NAME,
    reqs=[query_vector_req, query_text_req], # 传入两个请求
    ranker=RRFRanker(k=60), # 排名器最多只看前 60 名
    limit=1, # 最终结果数量
    output_fields=["title", "genre", "plot", "release_year"],
)

# 查看输出结果
for hits in rrf_results:
    print(hits)
    for hit in hits:
        print(hit['distance'])
        print(hit)


# --- 场景 B：使用 WeightedRanker (加权平均) ---
print("\n=== WeightedRanker 搜索结果 ===")
weighted_results = client.hybrid_search(
    collection_name=COLLECTION_NAME,
    # todo 权重顺序和reqs的顺序一致！！
    reqs=[query_vector_req, query_text_req],
    ranker=WeightedRanker(0.9, 0.1),
    limit=3,
    output_fields=["title", "genre", "plot", "release_year"],
)

# 查看输出结果
for hits in weighted_results:
    print(hits)
    for hit in hits:
        print(hit['distance'])
        print(hit)


