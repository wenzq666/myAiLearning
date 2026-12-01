import os

# todo: 1-本地ollama嵌入模型
from langchain_ollama import OllamaEmbeddings

# ollama pull mxbai-embed-large:latest
model = OllamaEmbeddings(model="mxbai-embed-large:latest")
# 获取一段文本的向量
ret1 = model.embed_query("我喜欢你")
print(len(ret1), ret1)
# 获取多段文本的向量
ret2 = model.embed_documents(["我喜欢你", "我稀饭你", "晚上吃啥"])
print(len(ret2), len(ret2[0]), ret2)

print('=' * 80)

# todo: 2-本地HuggingFace嵌入模型文件直接调用
from langchain_huggingface import HuggingFaceEmbeddings

model = HuggingFaceEmbeddings(
    # 模型文件夹路径
    model_name="../04-EduRAG项目/rag_qa/models/m3e-base"
)
# 获取一段文本的向量
ret1 = model.embed_query("我喜欢你")
print(len(ret1), ret1)
# 获取多段文本的向量
ret2 = model.embed_documents(["我喜欢你", "我稀饭你", "晚上吃啥"])
print(len(ret2), len(ret2[0]), ret2)

print('=' * 80)

# todo: 3-云上嵌入模型
# 阿里通义嵌入模型专用类
from langchain_community.embeddings import DashScopeEmbeddings

# 创建模型对象 不传model参数，就默认使用阿里云默认的嵌入模型
# 固定调用 https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding
# 可以在阿里百炼平台模型广场，通过文本向量标签按钮查看文本嵌入模型
model = DashScopeEmbeddings(
    model='text-embedding-v4',
    # 注意api_key参数名称是dashscope_api_key！
    dashscope_api_key=os.environ.get("DASHSCOPE_API_KEY")
)
# 获取一段文本的向量
ret1 = model.embed_query("我喜欢你")
print(len(ret1), ret1)
# 获取多段文本的向量
ret2 = model.embed_documents(["我喜欢你", "我稀饭你", "晚上吃啥"])
print(len(ret2), len(ret2[0]), ret2)
