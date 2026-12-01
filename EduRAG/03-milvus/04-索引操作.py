from pymilvus import MilvusClient, DataType

# milvus连接客户端对象
client = MilvusClient("http://192.168.88.128:19530")

client.use_database('my_study') # 使用数据库

# 集合名字
COLLECTION_NAME = 'LangChainCollection'
# 删除索引
try:
    client.drop_index(
        collection_name=COLLECTION_NAME,
        index_name="vector_index"
    )
    client.drop_index(
        collection_name=COLLECTION_NAME,  # 集合名
        index_name='title_index'  # 要删除的索引名
    )
except Exception as e:
    print(e)

# 创建索引的创建对象
index_params = client.prepare_index_params()

# 索引的创建对象 添加向量索引
index_params.add_index(
    field_name="vector",  # 向量字段名
    index_name="vector_index",  # 可选，为索引起个名字
    index_type="IVF_FLAT",  # 索引类型
    metric_type="IP",  # 度量方式
    params={"nlist": 128}  # 索引参数nlist：聚类数量
)

# 添加标量索引
index_params.add_index(
    field_name="title",  # 字段名
    index_name="title_index",  # 可选，为索引起个名字
    index_type="AUTOINDEX",  # 标量索引类型
)

# 创建索引
client.create_index(
    collection_name=COLLECTION_NAME,  # 集合名
    index_params=index_params
)
print("向量及标量字段的索引均已创建成功！")

# 查看索引
index_list = client.list_indexes(COLLECTION_NAME)
print(index_list)

for index in index_list:
    print('*' * 30)
    print("索引名称：", index)
    # 查看具体某个索引的详细配置
    index_detail = client.describe_index(
        collection_name=COLLECTION_NAME,
        index_name=index
    )
    print(f"\n【{index}】索引的详细配置：", index_detail)
