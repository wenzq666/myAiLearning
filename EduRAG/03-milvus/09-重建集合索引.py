from pymilvus import MilvusClient, DataType, FunctionType, Function  # 导包

client = MilvusClient(uri="http://192.168.88.128:19530")
client.use_database('my_study') # 使用数据库
# 集合名字
COLLECTION_NAME = 'LangChainCollection'

# todo schema规定字段
# 定义schema
schema = client.create_schema(enable_dynamic_field=True)
# 主键
schema.add_field(
    field_name="id",  # 字段名
    datatype=DataType.INT64,  # 类型
    is_primary=True,  # 主键
    auto_id=True,  # 自动id！
    description="主键，电影ID"
)
# 标量字段（文档内容）
schema.add_field(
    field_name="genre",
    datatype=DataType.INT64,
    # is_partition_key=True, # 分区标量声明
    # description="分区标量（分区键），电影类别"
    description="标量，电影类别，为了后边演示分区操作，取消了分区键的设置"
)
schema.add_field(field_name="title",
                 datatype=DataType.VARCHAR,
                 max_length=200,
                 description="普通标量，电影名称，向量内容1",
                 )
schema.add_field(field_name="plot",
                 datatype=DataType.VARCHAR,
                 max_length=500,
                 description="普通标量，电影介绍，向量内容2")
# todo 多了个标量字段，是2个向量字段的原内容
schema.add_field(field_name="title_plot",
                 datatype=DataType.VARCHAR,
                 max_length=800,
                 description="普通标量，电影名称+介绍，向量内容3",
                 # todo 启用分词器 BM25算法要求输入字段开启分词器
                 enable_analyzer=True,
                 # 分词器参数：中文分词
                 analyzer_params={"type": "chinese"}
                 )
schema.add_field(field_name="duration_minutes",
                 datatype=DataType.INT32,
                 nullable=True,
                 description="普通标量，电影时长")
schema.add_field(field_name="release_year",
                 datatype=DataType.INT32,
                 nullable=True,
                 description="普通标量，上映年份")
# 稠密向量字段
schema.add_field(
    field_name="dense_vector",
    datatype=DataType.FLOAT_VECTOR,
    dim=1024,  # 只有稠密向量才需要指定dim，要和向量模型产生维度一致
    description="稠密，【title电影名字+plot电影介绍】转换的向量"
)
# todo 多了个 稀疏向量字段
schema.add_field(
    field_name="sparse_vector",
    datatype=DataType.SPARSE_FLOAT_VECTOR,
    description="稀疏，【title电影名字+plot电影介绍】转换的向量"
)
# todo 稀疏向量生成函数
#  只要往title_plot字段写入文本，就自动调用BM25算法
#  将其转换为稀疏向量，并存入sparse_vector字段中。
bm25_func = Function(
    name="title_plot_bm25_func",
    input_field_names=["title_plot"],
    output_field_names=["sparse_vector"],
    function_type=FunctionType.BM25,  # todo BM25算法
    description='只要往title_plot字段写入文本，就自动调用本函数，使用BM25生成稀疏向量'
)
# 稀疏向量生成函数添加到schema中
schema.add_function(bm25_func)

# todo 创建集合
client.drop_collection(COLLECTION_NAME)  # 先删除再创建集合
client.create_collection(
    collection_name=COLLECTION_NAME,
    schema=schema,
    # 没有指定分区数量，会自动建立16个分区
    # 但有分区标量，依旧会依旧分区键把数据放到不同的分区中
    # 如果不设分区数量，也没有分区键，就只有一个_default分区
    description='为了后边演示分区操作，取消了分区数量的设置',
)

# todo 索引
index_params = client.prepare_index_params()
# todo 为稀疏向量字段 'sparse_vector' 添加索引
index_params.add_index(
    field_name="sparse_vector",
    index_name="sparse_vector_index",
    index_type="AUTOINDEX",  # 索引类型
    metric_type="BM25",  # 度量方式
)
# 为向量字段 'dense_vector' 添加索引
index_params.add_index(
    field_name="dense_vector",  # 字段名
    index_name="dense_vector_index",  # 可选，为索引起个名字
    index_type="IVF_FLAT",  # 索引类型
    metric_type="IP",  # 度量方式
    params={"nlist": 128}  # 索引参数nlist：IVF（聚类）簇的数量
)
# 标量字段 'title' 添加索引
index_params.add_index(
    field_name="title",  # 字段名
    index_name="title_index",  # 可选，为索引起个名字
    index_type="AUTOINDEX",  # 标量索引类型
)
# 创建索引：将定义好的索引参数应用到集合中
client.create_index(
    collection_name=COLLECTION_NAME,  # 集合名
    index_params=index_params,  # 索引参数对象
)

# 查看该集合下所有的索引名称列表
index_list = client.list_indexes(COLLECTION_NAME)
print("集合中的索引名称列表：", index_list)
