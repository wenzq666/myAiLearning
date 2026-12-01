from pymilvus import MilvusClient
import os
from langchain_community.embeddings import DashScopeEmbeddings
from dotenv import load_dotenv
load_dotenv()


api_key=os.environ.get("AliApiKey")



model = DashScopeEmbeddings(
    dashscope_api_key=api_key,
    model="text-embedding-v4"
)

# 初始化客户端
client = MilvusClient(uri="http://192.168.88.128:19530")
client.use_database('my_study') # 使用数据库
COLLECTION_NAME = 'LangChainCollection'

# 确保集合已加载（必须加载才能查询）
client.load_collection(COLLECTION_NAME)

# print("===================== 1. 标量查询 =====================")
#
# # 1.1 根据主键id查询（单条数据）
# res = client.query(
#     collection_name=COLLECTION_NAME,
#     filter="id == 469594852634635949",  # 主键精确匹配
#     output_fields=["id", "title", "genre", "release_year", "plot"]  # 返回字段
# )
# print("🔍 主键查询结果：")
# for item in res:
#     print(item)
#
# # 1.2 根据分类（分区标量）查询（genre=1 科幻片）
# res = client.query(
#     collection_name=COLLECTION_NAME,
#     filter="genre == 1",
#     limit=5,  # 最多返回5条
#     output_fields=["title", "genre", "release_year", "duration_minutes"]
# )
# print("\n🔍 科幻片查询结果：")
# for item in res:
#     print(item)
#
#
# # 1.4 模糊匹配（标题包含"人"）
# res = client.query(
#     collection_name=COLLECTION_NAME,
#     filter='title like "%人%"',
#     output_fields=["title", "plot"]
# )
# print("\n🔍 标题含'地球'的电影：")
# for item in res:
#     print(item)
#
# # 1.5 多条件组合查询（科幻片 + 时长>150分钟 + 2015年后上映）
# res = client.query(
#     collection_name=COLLECTION_NAME,
#     filter="genre == 1 && duration_minutes > 150 && release_year >= 2015",
#     output_fields=["title", "duration_minutes", "release_year"]
# )
# print("\n🔍 组合条件查询：")
# for item in res:
#     print(item)
#
#
# print("===================== 2. 向量搜索 =====================")
# # 2.1 构造查询文本（语义：人类穿越虫洞寻找新家园）
# query_text = "人类穿越虫洞寻找适合居住的新星球"
# # 生成查询向量
# query_vector = model.embed_documents([query_text])[0]
#
# # 2.2 执行向量搜索
# res = client.search(
#     collection_name=COLLECTION_NAME,
#     data=[query_vector],  # 必须传列表格式
#     limit=3,  # 返回最相似的3条
#     metric_type="IP",  # 与索引一致：内积相似度
#     output_fields=["title", "genre", "plot", "release_year"]  # 返回字段
# )
#
# print("\n🔍 向量语义搜索结果：")
# # 解析结果（外层是批次，内层是单条数据）
# for hits in res:
#     print(hits)
#     for hit in hits:
#         print(f"相似度分数：{hit['distance']:.4f}")
#         print(f"电影名称：{hit['entity']['title']}")
#         print(f"电影分类：{hit['entity']['genre']}")
#         print(f"剧情简介：{hit['entity']['plot']}\n")


print("===================== 3. 过滤搜索 =====================")
# 需求：只在【喜剧片(genre=2)】中，搜索语义为"穿越回过去改变人生"的电影
query_text = "穿越回过去改变人生"
query_vector = model.embed_documents([query_text])[0]

res = client.search(
    collection_name=COLLECTION_NAME,
    data=[query_vector],
    limit=3,
    metric_type="IP",
    filter="genre == 2",  # 核心：标量过滤条件
    output_fields=["title", "genre", "plot", "duration_minutes"]
)

print("\n🔍 过滤搜索（喜剧片+语义检索）结果：")
for hits in res:
    for hit in hits:
        print(f"相似度分数：{hit['distance']:.4f}")
        print(f"电影名称：{hit['entity']['title']}")
        print(f"分类：{hit['entity']['genre']}（喜剧片）")
        print(f"时长：{hit['entity']['duration_minutes']}分钟\n")


print("===================== 补充：查询辅助操作 =====================")
# 1. 统计满足条件的数据总数
count = client.query(
    collection_name=COLLECTION_NAME,
    filter="genre == 2",
    output_fields=["count(*)"]  # 统计数量
)
print(f"\n科幻片总条数：{count[0]['count(*)']}")

# 2. 释放集合内存（查询完成后释放）
client.release_collection(COLLECTION_NAME)
print("✅ 集合已释放内存")