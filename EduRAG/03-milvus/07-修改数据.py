from pymilvus import MilvusClient



client = MilvusClient(uri="http://192.168.88.128:19530")
client.use_database('my_study') # 使用数据库
COLLECTION_NAME = 'LangChainCollection'
print(client.get_collection_stats(COLLECTION_NAME))

# 要修改的标题
target_title = "夏洛特烦恼"

# 查询目标数据
query_res = client.query(
    collection_name=COLLECTION_NAME,
    filter=f'title == "{target_title}"'
)
old_record = query_res[0] # 完整数据
print(old_record['release_year']) # 要被修改的原数据

# todo 构造更新后的全量数据
update_data = [{
    "id": old_record["id"],  # 必须带上主键 ID
    # 复用原向量（若标题或剧情变了，就需重新 embed）
    "vector": old_record["vector"],
    "genre": old_record["genre"],
    "title": old_record["title"],
    "duration_minutes": old_record["duration_minutes"],
    "release_year": 9999,  # todo 将年份从 2015 修改为 9999
    "plot": old_record["plot"]
}]

upsert_res = client.upsert(
    collection_name=COLLECTION_NAME,
    data=update_data
)

# 刷新并重新加载，使修改对搜索立即生效
client.flush(collection_name=COLLECTION_NAME)
client.load_collection(COLLECTION_NAME)

# 查询目标数据
query_res = client.query(
    collection_name=COLLECTION_NAME,
    filter=f'title == "{target_title}"'
)
old_record = query_res[0] # 完整数据
print(old_record['release_year']) # 要被修改的原数据
print(client.get_collection_stats(COLLECTION_NAME))