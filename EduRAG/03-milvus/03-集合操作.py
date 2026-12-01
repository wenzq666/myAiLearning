from pymilvus import MilvusClient, DataType

# milvus连接客户端对象
client = MilvusClient("http://192.168.88.128:19530")


if 'my_study' not in client.list_databases():
    # 创建数据库
    client.create_database('my_study')
else:
    client.use_database('my_study') # 使用数据库
print(client.list_databases())

# 集合名字
COLLECTION_NAME = 'LangChainCollection'
if client.has_collection(COLLECTION_NAME):
    client.drop_collection(COLLECTION_NAME)

# 定义集合的字段规定对象
schema = client.create_schema(enable_dynamic_field=True)

# 定义字段
# 主键字段
schema.add_field(
    field_name="id",  # 字段名
    datatype=DataType.INT64,  # 类型
    is_primary=True,  # 主键
    auto_id=True,  # 自动id！
    description="主键，电影ID"
)

# 向量字段
schema.add_field(
    field_name="vector",
    datatype=DataType.FLOAT_VECTOR,  # 稠密向量类型
    dim=1024,  # 维度
    description="向量字段，嵌入向量"
)

# 分区字段
schema.add_field(
    field_name="genre",
    datatype=DataType.INT64,
    is_partition_key=True,  # 分区字段
    description="分区标量（分区键），电影类别"
)

# 标量字段（文档内容）
schema.add_field(field_name="title",
                 datatype=DataType.VARCHAR,
                 max_length=200,
                 description="普通标量，电影名称，向量内容来源1")
schema.add_field(field_name="plot",
                 datatype=DataType.VARCHAR,
                 max_length=500,
                 description="普通标量，电影介绍，向量内容来源2")
schema.add_field(field_name="duration_minutes",
                 datatype=DataType.INT32,
                 nullable=True,
                 description="普通标量，电影时长")
schema.add_field(field_name="release_year",
                 datatype=DataType.INT32,
                 nullable=True,
                 description="普通标量，上映年份")

# 删除集合
if client.has_collection(COLLECTION_NAME):
    client.drop_collection(COLLECTION_NAME)

# 创建集合
client.create_collection(
    collection_name=COLLECTION_NAME,  # 集合名
    schema=schema,  # 字段规定对象
    num_partitions=7,  # 分区数
    description="自定义描述信息"
)

# 查看所有集合
print(client.list_collections())

# 查看集合的完整结构
print(client.describe_collection(COLLECTION_NAME))

# 查看增改操作的数据总数
print(client.get_collection_stats(COLLECTION_NAME))

# 查看集合的字段信息
for field in client.describe_collection(COLLECTION_NAME)['fields']:
    print("-" * 30)
    print(f"字段名: {field['name']}")
    print(f"  类型: {DataType(field['type']).name}")
    print(f"  描述: {field['description']}")
    print(f"  是否为主键: {field.get('is_primary', False)}")
    print(f"  是否为分区标量: {field.get('is_partition_key', False)}")
    # 如果是向量字段，提取并打印它的维度(dim)
    if 'dim' in field.get('params', {}):
        print(f"  向量维度: {field['params']['dim']}")
