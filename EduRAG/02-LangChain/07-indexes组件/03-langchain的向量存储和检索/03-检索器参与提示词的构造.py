"""
提示词：用户的提问 + 向量库中检索到的参考资料
"""
import os
from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()
api_key=os.environ.get("AliApiKey")

# 0. 具体的提问
query = "怎么减肥？"

# 1. 初始化模型
model = ChatTongyi(model="qwen3.7-max", api_key=api_key) # 聊天模型
# 嵌入模型
embedding_model = DashScopeEmbeddings(
    model="text-embedding-v4",
    dashscope_api_key=api_key
)

# 2. 向量库（数据准备）
vector_store = InMemoryVectorStore(embedding=embedding_model)
vector_store.add_texts([
    "减肥就是要少吃多练",
    "在减脂期间吃东西很重要,清淡少油控制卡路里摄入并运动起来",
    "跑步是很好的运动哦"
])

# 3. 检索器查询结果
# 向量库包装成检索器
retriever = vector_store.as_retriever(
    search_type='similarity',
    search_kwargs={'k':1}
)
res_list = retriever.invoke(query)

# 4. 定义函数：拼接提示词模板中的【参考资料:{context}】
def get_context(res_list):
    # 拼接提示词模板中的【参考资料:{context}】
    # res_list：retriever.invoke(xxxx)的查询结果
    context = "["
    for res in res_list:
        context += res.page_content
    context += "]"
    return context
context = get_context(res_list)

# 5. 提示词模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "以我提供的已知参考资料为主，简洁和专业的回答用户问题。参考资料:{context}。"),
    ("user", "用户提问：{input}")
])

# 6. 定义函数：输出完整提示词
def print_prompt(prompt):
    print(prompt.to_string())
    print("=" * 20)
    return prompt

# 7. 构造链：
# 提示词模板接收 {"input": 具体提问, "context": 从向量库中检索出的结果}
chain = prompt | print_prompt | model | StrOutputParser()

# 8. 调用链，输出结果
res = chain.invoke(
    {"input": query, "context": context}
)
print(res)