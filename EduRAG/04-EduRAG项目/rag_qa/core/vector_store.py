import sys, torch
# 导入 hashlib 模块，用于生成唯一 ID 的哈希值md5
import hashlib
# 导入 Milvus 相关类
from pymilvus import MilvusClient, DataType, AnnSearchRequest, WeightedRanker
# 导入 Document 类，用于创建文档对象
from langchain_core.documents import Document
# 导入BGE-M3模型嵌入函数，用于生成文档和查询的向量
from milvus_model.hybrid import BGEM3EmbeddingFunction
# 导入CrossEncoder，接入重排模型，用于重排序
from sentence_transformers import CrossEncoder

from base import Config, logger, get_abs_path
# 导入 process_documents文档加载、分割处理函数
from rag_qa.core.process_documents import process_documents


class VectorStore:
    """milvus存储 检索"""
    def __init__(self,
                 host=Config.MILVUS_HOST,
                 port=Config.MILVUS_PORT,
                 database=Config.MILVUS_DATABASE,
                 collection=Config.MILVUS_COLLECTION,
                 ):

        # milvus客户端
        self.client = MilvusClient(
            uri=f'http://{host}:{port}',
            db_name=database
        )
        self.collection_name = collection # milvus集合名称

        # 确定使用cpu还是gpu
        # self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = Config.DEVICE
        logger.info(f"Using device: {self.device}")

        # 初始化BGE-M3模型嵌入函数
        self.embedding_function = BGEM3EmbeddingFunction(
            Config.EMBEDDING_MODEL_PATH, # 模型路径
            device=self.device, # cpu or gpu
            # 如果使用gpu 就使用16位半精度稠密向量 默认fp32
            use_fp16=(self.device == "cuda")
            # use_fp16=False
        )

        # 初始化BGE-RERANKER 重排序模型
        self.reranker = CrossEncoder(
            Config.RERANK_MODEL_PATH, # 模型路径
            device=self.device, # cpu or gpu
            # max_length=512, # 最大长度 bge-reranker-large支持8192
        )

        # 获取嵌入模型的维度数
        self.dense_dim = self.embedding_function.dim['dense']

        # 创建、加载向量库集合
        self._create_or_load_collection()


    def _test_INIT(self):
        """测试初始化"""
        print("测试 ➡️ 初始化功能")
        print(self.client.list_collections())
        print(self.device)
        # VectorStore._test_BGE_M3()
        # VectorStore._test_BGE_RERANKER_LARGE()
        print(self.dense_dim)


    def _test_BGE_M3(self):
        print("测试 ➡️ BGE-M3模型批量产生向量")
        texts = [
            "需要劳动合同、医疗诊断证明、工伤认定申请表",
            "需要身份证、户口本、结婚证",
            "需要租房合同、房东身份证"
        ]
        embeddings = self.embedding_function(texts)
        print('-' * 20, '输出的向量的细节➡️ ：')
        print('1. embeddings.keys:', embeddings.keys())
        print('2. 稠密向量数量:', len(embeddings['dense']))
        print('3. 一个稠密向量:', embeddings['dense'][0])
        print('4. 稀疏向量矩阵:', embeddings['sparse'])
        print('5. 第一个稀疏向量的COO格式:', embeddings['sparse'][0])
        print('6. 第一个稀疏向量的CSR格式:', embeddings['sparse'][0].tocsr())
        print('6. 第一个稀疏向量的CSR格式:', embeddings['sparse'][[0]])
        print('7. 第1个稀疏向量的列号列表:', embeddings["sparse"][[0]].indices)
        print('7. 第1个稀疏向量的列号列表:', embeddings["sparse"][0].tocsr().indices)
        print('8. 第1个稀疏向量的权重列表:', embeddings["sparse"][[0]].data)
        print('8. 第1个稀疏向量的权重列表:', embeddings["sparse"][0].tocsr().data)
        print('-'*20)

    def _test_BGE_RERANKER_LARGE(self):
        print("测试 ➡️ BGE-RERANKER-LARGE模型")
        """测试BGE-RERANKER-LARGE模型"""
        # 你的问题
        query = "工伤认定需要什么材料？"
        # 候选文档
        docs = [
            "需要劳动合同、医疗诊断证明、工伤认定申请表",
            "需要身份证、户口本、结婚证",
            "需要租房合同、房东身份证"
        ]
        # 构造嵌套列表，每个元素是一个列表，包含问题、文档，用于模型输入
        inputs = [[query, doc] for doc in docs]
        # 进模型计算分数
        scores = self.reranker.predict(inputs)
        # 按分数从高到低排序
        reranked = sorted(
            zip(docs, scores), # docs, scores 组成一对、一对的 ，这一对就是x
            key=lambda x: x[1], # x是被排序的每个元素，基于x[1]进行排序
            reverse=True # 大到小排序
        )
        # 输出结果
        print("重排序结果：")
        for doc, score in reranked:
            print(f"分数：{score:.2f} | 内容：{doc}")


    # 创建或加载向量库的集合
    def _create_or_load_collection(self):
        # 判断集合是否存在
        if not self.client.has_collection(self.collection_name):
            # 不存在就创建，先创建表字段结构对象
            schema = self.client.create_schema(
                auto_id=False, # 禁用自动ID
                enable_dynamic_field=True, # 启用动态字段
            )
            # 添加字段 主键ID
            schema.add_field(
                field_name="id",
                datatype=DataType.VARCHAR,
                max_length=100,
                is_primary=True,
            )
            # 标量 文本 字段
            schema.add_field(
                field_name='text', # 文本字段
                datatype=DataType.VARCHAR,
                max_length=65535,
            )
            # 根据设备类型确定向量类型
            # CPU使用FLOAT_VECTOR，GPU使用FLOAT16_VECTOR
            dense_type = DataType.FLOAT16_VECTOR \
                if self.device=='cuda' \
                else DataType.FLOAT_VECTOR
            # 稠密向量字段
            schema.add_field(
                field_name='dense_vector',
                datatype=dense_type,
                dim=self.dense_dim, # 维度和向量模型维度一致
            )
            # 稀疏向量字段
            schema.add_field(
                field_name='sparse_vector',
                datatype=DataType.SPARSE_FLOAT_VECTOR,
            )
            # 标量 父块id
            schema.add_field(
                field_name='parent_id',
                datatype=DataType.VARCHAR,
                max_length=100,
            )
            # 标量 父块内容
            schema.add_field(
                field_name='parent_content',
                datatype=DataType.VARCHAR,
                max_length=65535,
            )
            # 标量 学科类别
            schema.add_field(
                field_name='source',
                datatype=DataType.VARCHAR,
                max_length=50,
            )
            # 标量 时间戳
            schema.add_field(
                field_name='timestamp',
                datatype=DataType.VARCHAR,
                max_length=50,
            )

            # 索引对象
            index_params = self.client.prepare_index_params()
            # 创建稠密向量索引
            index_params.add_index(
                field_name='dense_vector', # 稠密向量字段
                index_name='dense_index', # 索引名称
                index_type='IVF_FLAT', # 索引类型
                params={'nlist': 128}, # 索引参数
                metric_type='IP' # 度量类型
            )
            # 稀疏向量索引
            index_params.add_index(
                field_name='sparse_vector', # 稀疏向量字段
                index_name='sparse_index', # 索引名称
                index_type='SPARSE_INVERTED_INDEX', # 倒排索引
                metric_type="IP", # 内积
                params={"drop_ratio_build": 0.2} # 丢弃20%的低权重的词
            )
            """参数drop_ratio_build: 0.2 建索引时扔掉20%最没用的特征
             1. 一堆文章（向量），每篇有 1000 个词（维度）：
                 大部分词是停用词、不重要的小权重词（比如：的、是、和）。
                 建索引时，扔200个词权重小的词
             2. drop_ratio_build一般设为0.1~0.2，0.2是最佳实践
                 【永久丢失】一点精度，省空间、提速       
             """

            # 建集合
            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema, # 字段结构
                index_params=index_params # 索引
            )
            logger.info(f'集合 {self.collection_name} 创建成功')

        else: # 集合已经存在
            logger.info(f'集合 {self.collection_name} 已存在')

        # 加载集合
        self.client.load_collection(self.collection_name)
        # logger.info(f'集合 {self.collection_name} 加载成功')


    def _test_CREATE_OR_LOAD_COLLECTION(self):
        print("测试 ➡️ 创建、加载向量库集合")
        self._create_or_load_collection()
        # 查看集合的字段信息
        print(self.client.describe_collection(self.collection_name))

        # 查看所有的索引名
        index_list = self.client.list_indexes(self.collection_name)
        print("集合中的索引名称列表：", index_list)
        for index in index_list:
            print('*' * 30)
            print("索引名称：", index)
            # 查看具体某个索引的详细配置
            index_detail = self.client.describe_index(
                collection_name=self.collection_name,
                index_name=index
            )
            print(f"\n【{index}】索引的详细配置：", index_detail)


    # 向集合中添加数据
    def add_documents(self, documents:[Document]):
        # 提取文档内容
        texts = [doc.page_content for doc in documents]

        # 生成向量 BGE-M3模型生成向量
        # 输出: dict, 包含: dense(稠密向量列表), sparse(稀疏向量)
        embeddings = self.embedding_function(texts)
        # print(embeddings)

        # 定义存储全部数据的列表
        data_list =[]
        # 遍历每个文档Document 组装、插入
        for i, doc in enumerate(documents):
            # 基于md5(32位16进制)生成文档的唯一id
            text_hash = hashlib.md5(
                doc.page_content.encode('utf-8')).hexdigest()

            # 构造稀疏向量字典
            sparse_vector = {} # 一个文档的稀疏向量字典
            row = embeddings['sparse'][i].tocsr()
            indices = row.indices
            values = row.data
            # 组装稀疏向量
            # 遍历结束后 一个文档的稀疏向量 就构建成 ➡️ {token_id: weight, ...}
            for idx, value in zip(indices, values):
                sparse_vector[idx] = value

            # 组装单条文档数据
            data = {
                "id": text_hash,
                "text": doc.page_content,
                "dense_vector": embeddings['dense'][i],
                "sparse_vector": sparse_vector,
                "parent_id": doc.metadata['parent_id'],
                "parent_content": doc.metadata['parent_content'],
                "source": doc.metadata.get("source", "unknown"),
                "timestamp": doc.metadata.get("timestamp", "unknown")
            }
            data_list.append(data) # 添加单条数据到总数据列表
        print("data_list-->\n",data_list)

        # 如果data_list不是[] 就写入milvus数据库
        if data_list:
            # upsert = insert + update
            self.client.upsert(self.collection_name, data_list)
            logger.info(f"已插入 {len(data_list)} "
                        f"条数据到集合 {self.collection_name}")

    def _test_ADD_DOCUMENTS(self):
        print("测试 ➡️ 文档入库")
        # 加载并分割文档，获取所有子块构成的列表 [Document]
        documents = process_documents(
            directory_path=Config.DATA_DIR)
        print('子块文档数：', len(documents))
        # 添加数据
        self.add_documents(documents)

    # ========混合检索（粗排）+ 重排序（精排）=========
    # 混合检索
    def hybrid_search_with_rerank(
            self,
            query,
            k=Config.RETRIEVAL_K,
            source_filter=None
        ):
        """该函数用于执行混合检索(稠密 + 稀疏向量) + 结果重排序, 返回精准父文档
        :param query: 用户查询文本, 例如: AI学科的课程内容是什么?
        :param k: 混合检索返回的Top-K子块数量, 默认从conf中读取
        :param source_filter: 学科过滤条件, 例如: "ai", 仅检索ai学科的文档, None:不过滤
        :return: 重排序后的Top-M父文档列表
        """
        # 生成查询文本的向量(BEG-M3) {dense: [], sparse: []}
        query_embedding = self.embedding_function([query])
        # 提取稠密向量
        dense_query_vector = query_embedding['dense'][0]
        # 提取稀疏向量
        sparse_query_vector = {}
        row = query_embedding['sparse'][0].tocsr()
        # row.indices是索引列表
        # row.data是权重列表
        # print(row)
        for idx, value in zip(row.indices, row.data):
            sparse_query_vector[idx] = value

        # 过滤表达式字符串：按学科过滤
        filter_expr = f"source == '{source_filter}'" if source_filter else ""

        # 构建稠密向量检索请求对象
        dense_request = AnnSearchRequest(
            data=[dense_query_vector], # 查询向量
            anns_field='dense_vector', # milvus集合中稠密向量字段名
            # nprobe:10 表示探查10个簇 向量索引是IVF_FLAT类型
            # metric_type: "IP" 表示使用内积作为度量类型
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=k, # 返回的Top-K子块数量
            expr=filter_expr, # 过滤表达式字符串：按学科过滤
        )

        # 构建稀疏向量检索请求对象
        sparse_request = AnnSearchRequest(
            data=[sparse_query_vector], # 查询向量，是稀疏的
            anns_field='sparse_vector', # milvus集合中稀疏向量字段名
            param={"metric_type": "IP", "params": {}},
            limit=k, # 返回的Top-K子块数量
            expr=filter_expr, # 过滤表达式字符串：按学科过滤
        )

        # 创建加权排序器
        # 稠密向量-语义权重(1.0), 稀疏向量-关键词权重(0.7)
        # ranker = WeightedRanker(1.0, 0.7)

        # 执行hybrid混合检索
        results = self.client.hybrid_search(
            collection_name=self.collection_name, # 集合名
            reqs=[dense_request, sparse_request], # 检索请求对象列表
            ranker=WeightedRanker(1.0, 0.7),
            limit=k, # 返回的Top-K子块数量
            # 输出结果的字段
            output_fields=["text", 'parent_id', 'parent_content', 'source', 'timestamp']
            )

        # 将检索结果转换为Document对象列表, 目的: 统一格式, 方便后续重排
        topK_documents = [VectorStore._doc_from_hit(hit) for hit in results]

        # 通过子块文档 去提取父文档的文本内容 去重、构造并返回最终的父文档
        # parent_docs ==> [Document]
        parent_docs = VectorStore._get_unique_parent_docs(topK_documents)

        # 判断 当父文档数 < 最终需要的数量时，跳过重排序，直接返回
        if len(parent_docs) < Config.CANDIDATE_M:
            logger.info("长度不够，不进行重排序")
            return parent_docs

        # 进入重排序阶段
        # 构造 查询-文档 配对的列表
        logger.info("=====重排序======")
        pairs = [[query, doc.page_content] for doc in parent_docs]
        # 使用BEG-Reranker进行重排序，获取分数
        scores = self.reranker.predict(pairs)
        # 根据分数对父文档进行排序
        ranked_parent_docs = [
            doc for score, doc in
            sorted(zip(scores, parent_docs), reverse=True)
        ]
        # 最终返回TOP_M个父文档
        return ranked_parent_docs[:Config.CANDIDATE_M]


    @staticmethod
    def _doc_from_hit(hit):
        '''将检索的一个hit命中结果构造Document对象'''
        doc_list = []
        for ret in hit:
            hit_entity = ret['entity']
            doc = Document(
                page_content=hit_entity['text'],
                metadata={
                    "parent_id": hit_entity['parent_id'],  # 父文档id
                    # 父文档文本
                    "parent_content": hit_entity['parent_content'],
                    "source": hit_entity['source'],  # 学科
                    "timestamp": hit_entity['timestamp']  # 时间戳
                }
            )
            doc_list.append(doc)
        return doc_list

    @staticmethod
    def _get_unique_parent_docs(topK_documents):
        """从子块列表中提取全部父文档的文本内容，
        去重、构造并返回[Document]"""
        parent_ids = set() # 父文档id集合，用于去重
        unique_docs = [] # 去重后的父文档列表

        for docs in topK_documents:
            for doc in docs:
            # print(len(doc), doc[0])
                parent_id = doc.metadata.get('parent_id', None) # 父文档id
                # 判断父文档id不在集合中，就加入结果 TODO 这里自动去重
                if parent_id and (parent_id not in parent_ids):
                    parent_ids.add(parent_id) # 加入父文档id集合
                    # 获取父文档文本内容 ，注意这里的doc还是子块文档
                    parent_content = doc.metadata.get('parent_content')
                    # 构造父文档对象
                    parent_doc = Document(
                        page_content=parent_content, # 文本内容
                        metadata=doc.metadata # 父文档直接使用子文档的元数据
                    )
                    unique_docs.append(parent_doc)
        # 最后返回去重后的父文档列表
        return unique_docs


    def _test_HYBRID_SEARCH_WITH_RERANK(self, query):
        print(f'测试 ➡️ 混合检索 + 重排序: {query}')
        ret = self.hybrid_search_with_rerank(query)
        print(f'返回结果数量: {len(ret)}')
        for doc in ret:
            print('-'*20)
            print(doc.__dict__.keys())
            print(doc.metadata.keys())
            print(doc.page_content[:50])



if __name__ == '__main__':
    # VectorStore()._test_INIT()
    # VectorStore()._test_BGE_M3()
    # VectorStore()._test_BGE_RERANKER_LARGE()
    # VectorStore()._test_CREATE_OR_LOAD_COLLECTION()

    vector_store = VectorStore()
    # vector_store._test_ADD_DOCUMENTS()

    print('测试 ➡️ 混合检索')
    # vector_store = VectorStore()
    vector_store._test_HYBRID_SEARCH_WITH_RERANK('大模型课程介绍')
    # vector_store._test_HYBRID_SEARCH_WITH_RERANK('语言模型评估指标')


    # day05完成