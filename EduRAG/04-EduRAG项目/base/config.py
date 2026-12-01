import configparser, os
from base.path_tools import get_abs_path


class Config:
    # 配置文件的相对路径（相对于项目根路径）
    CONFIG_REL_NAME = 'config.ini'

    def __init__(self, config_file=None):
        # 默认使用项目根目录下的配置文件
        if config_file is None:
            config_file = get_abs_path(Config.CONFIG_REL_NAME)
        # 配置解析对象
        self.config = configparser.ConfigParser()
        # 读取配置文件
        self.config.read(config_file, encoding='utf-8')

        # 日志配置
        self._LOG_REL_DIR = self.config.get('log', 'log_dir')
        # 日志文件所在目录的绝对路径
        self.LOG_DIR = get_abs_path(self._LOG_REL_DIR)
        self.LOG_CONSOLE_LEVEL = self.config.getint('log', 'log_console_level', fallback=10)
        self.LOG_FILE_LEVEL = self.config.getint('log', 'log_file_level')

        # Mysql配置
        self.MYSQL_HOST = self.config.get('mysql', 'host')
        self.MYSQL_PORT = self.config.getint('mysql', 'port')
        self.MYSQL_USER = self.config.get('mysql', 'user')
        self.MYSQL_PASSWORD = self.config.get('mysql', 'password')
        self.MYSQL_DB = self.config.get('mysql', 'database')
        self.MYSQL_TABLE = self.config.get('mysql', 'table')

        # Redis配置
        self.REDIS_HOST = self.config.get('redis', 'host')
        self.REDIS_PORT = self.config.getint('redis', 'port')
        self.REDIS_PASSWORD = self.config.get('redis', 'password')
        self.REDIS_DB = self.config.getint('redis', 'db')
        self.REDIS_TTL = self.config.getint('redis', 'ttl')


        # todo ======= RAG新增配置 =======
        # Milvus配置
        self.MILVUS_HOST = self.config.get('milvus', 'host', fallback='127.0.0.1')
        self.MILVUS_PORT = self.config.getint('milvus', 'port', fallback=19530)
        self.MILVUS_DATABASE = self.config.get('milvus', 'database_name', fallback='default')
        self.MILVUS_COLLECTION = self.config.get('milvus', 'collection_name', fallback='test')

        # 数据配置
        self.DATA_DIR = get_abs_path(self.config.get('data', 'data_dir', fallback='data'))

        # 模型配置
        self.LLM_MODEL = self.config.get('model', 'dashscope_model', fallback='qwen-plus')

        try: # 云上模型APIKey
            self.DASHSCOPE_API_KEY = self.config.get('model', 'dashscope_api_key')
        except: # 本地环境变量获取
            self.DASHSCOPE_API_KEY = os.getenv(self.config.get('model', 'env_api_key', fallback='API KEY ERROR!!'))

        self.DASHSCOPE_BASE_URL = self.config.get('model', 'daskscope_base_url', fallback='')
        # 本地向量模型目录绝对路径
        self.EMBEDDING_MODEL_PATH = get_abs_path(self.config.get('model', 'embedding_path', fallback=''))
        # 本地重排序模型目录绝对路径
        self.RERANK_MODEL_PATH = get_abs_path(self.config.get('model', 'rerank_path', fallback=''))

        # 本地预训练的BERT模型在项目路径中的相对路径
        self.BERT_PATH = get_abs_path(self.config.get('model', 'bert_base_path', fallback=''))
        # 针对BERT模型微调后 新模型在项目路径中的相对路径
        self.BERT_QUERY_PATH = get_abs_path(self.config.get('model', 'bert_query_classifier_path', fallback=''))
        # 训练的BERT模型的数据集在项目路径中的相对路径
        self.BERT_TRAIN_DATA = get_abs_path(self.config.get('model', 'bert_train_data', fallback=''))


        # 检索参数
        # 父块大小
        self.PARENT_CHUNK_SIZE = self.config.getint('retrieval', 'parent_chunk_size', fallback=1200)
        # 子块大小
        self.CHILD_CHUNK_SIZE = self.config.getint('retrieval', 'child_chunk_size', fallback=300)
        # 块重叠大小
        self.CHUNK_OVERLAP = self.config.getint('retrieval', 'chunk_overlap', fallback=50)
        # 检索返回数量
        self.RETRIEVAL_K = self.config.getint('retrieval', 'retrieval_k', fallback=5)
        # 最终候选数量
        self.CANDIDATE_M = self.config.getint('retrieval', 'candidate_m', fallback=2)

        # 应用配置
        # 有效来源列表
        self.VALID_SOURCES = eval(
            self.config.get('app', 'valid_sources', fallback='["ai", "java", "test", "ops", "bigdata"]'))
        # 客服电话
        self.CUSTOMER_SERVICE_PHONE = self.config.get('app', 'customer_service_phone', fallback='400-1234567')

        # 设备配置
        self.DEVICE = self.config.get('device', 'device', fallback='cpu')


# 实例化，全局使用（模块级全局单例对象）
Config = Config()


if __name__ == '__main__':
    print(Config.LOG_DIR)
    print(Config.REDIS_PORT)