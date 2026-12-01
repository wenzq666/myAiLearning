import os

from langchain_community.embeddings import DashScopeEmbeddings
from dotenv import load_dotenv

load_dotenv()

print(os.environ.get('AliApiKey'))
api_key=os.environ.get("AliApiKey")
# 嵌入模型
emb_model = DashScopeEmbeddings(
    model="text-embedding-v4",
    dashscope_api_key=api_key
)

# TODO pip install faiss-cpu==1.14.3 chromadb==1.5.9 langchain-chroma==1.1.0
# ----------------------
# 1. 内存向量库（进程结束数据消失）
# ----------------------
def get_in_memory_vector_store(texts):
    from langchain_core.vectorstores import InMemoryVectorStore
    store = InMemoryVectorStore(embedding=emb_model)
    store.add_texts(texts)
    return store

# ----------------------
# 2. Chroma
# ----------------------
def get_chroma_vector_store(texts):
    chroma_db_path = './chroma_db'
    # from langchain_community.vectorstores import Chroma
    from langchain_chroma import Chroma
    try: # 先尝试加载已有库
        store = Chroma(embedding_function=emb_model,
                       persist_directory=chroma_db_path)
        if store._collection.count() > 0:
            return store # 有数据就不插入，避免数据重复
    except:
        pass
    # 无数据才创建并插入
    store = Chroma.from_texts(
        texts=texts,
        embedding=emb_model,
        persist_directory=chroma_db_path
    )
    return store

# ----------------------
# 3. FAISS（自动去重）
# ----------------------
def get_faiss_vector_store(texts):
    faiss_db_path = './faiss_db'
    from langchain_community.vectorstores import FAISS
    store = FAISS.from_texts(texts=texts, embedding=emb_model)
    store.save_local(faiss_db_path)
    return store

# ----------------------
# 测试
# ----------------------
if __name__ == '__main__':
    texts = ["我喜欢Python", "函数用def定义", "类用class定义", "函数名不能以数字开头"]
    query = '怎么写函数'

    store_list = []
    store_list.append(get_in_memory_vector_store(texts))
    store_list.append(get_chroma_vector_store(texts))
    store_list.append(get_faiss_vector_store(texts))

    for store in store_list:
        print('*'*10, store.__class__.__name__)
        # 相似度搜索，k=1表示返回最相似的1个结果
        docs = store.similarity_search(query=query, k=2)
        print(docs)
        print(docs[0].page_content)