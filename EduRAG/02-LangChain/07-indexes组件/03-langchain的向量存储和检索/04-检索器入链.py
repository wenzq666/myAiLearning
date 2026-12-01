"""
提示词：用户的提问 + 向量库中检索到的参考资料
"""
import os

from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()
api_key=os.environ.get("AliApiKey")

# 1. 初始化模型
model = ChatTongyi(model="qwen-plus", api_key=api_key)  # 聊天模型
# 嵌入模型
embedding_model = DashScopeEmbeddings(
    model="text-embedding-v4",
    dashscope_api_key=api_key
)

# 2. 向量库（数据准备）、检索器
vector_store = InMemoryVectorStore(embedding=embedding_model)
vector_store.add_texts([
    "减肥就是要少吃多练",
    "在减脂期间吃东西很重要,清淡少油控制卡路里摄入并运动起来",
    "跑步是很好的运动哦"
])
# 向量库包装成检索器
retriever = vector_store.as_retriever(
    search_type='similarity',
    search_kwargs={'k': 1}
)


# res_list = retriever.invoke(xxxx) 能invoke的都能入链

# 3. 定义函数：拼接提示词模板中的【参考资料:{context}】
def get_context(res_list: list[Document]):
    # 拼接提示词模板中的【参考资料:{context}】
    # res_list：retriever.invoke(xxxx)的查询结果
    if not res_list:
        return "无相关参考资料"
    context = "["
    for res in res_list:
        context += res.page_content
    context += "]"
    return context  # str


# 4. 提示词模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "以我提供的已知参考资料为主，简洁和专业的回答用户问题。参考资料:{context}。"),
    ("user", "用户提问：{input}")
])


# 5. 定义函数：输出完整提示词
def print_prompt(prompt):
    print(prompt.to_string())
    print("=" * 20)
    return prompt


# 6. 构造链：
chain = (
    # 字典可以入链，retriever检索器对象可以入链
    # RunnablePassthrough() ：接收chain.invoke(query)的参数query
    # RunnablePassthrough()传递参数给retriever检索器对象
    # get_context函数：拼接提示词模板中的【参考资料:{context}】
        {"input": RunnablePassthrough(),
         "context": retriever | get_context}
        # 提示词模板接收 {"input": 具体提问, "context": 从向量库中检索出的结果}
        | prompt  # 提示词模板
        | print_prompt  # 输出提示词函数
        | model  # 聊天模型
        | StrOutputParser()  # 结果解析
)

# 具体的提问
query = "怎么减肥？"
# 调用链，输出结果
res = chain.invoke(query)
print(res)

""" 注意输入输出的差异
chain = retriever|prompt|print_prompt|model|StrOutputParser()

retriever:
    - 输入str：用户的提问       
    - 输出list[Document]：向量库的检索结果  
prompt:
    - 输入dict：用户的提问 + 向量库的检索结果   
    - 输出PromptValue：完整的提示词                 
"""
