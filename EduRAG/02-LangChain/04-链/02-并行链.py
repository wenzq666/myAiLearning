import os


from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv



load_dotenv()
api_key=os.environ.get("AliApiKey")

model = ChatTongyi(
    model='qwen-plus',
    api_key=api_key,
    temperature=0.7,
    max_tokens=150
)

print("\n--- 并行链 (Parallel Chain) 示例 ---")
# 定义两条独立的子流水线
chain1 = (
    ChatPromptTemplate.from_template("写一首关于{topic}的诗。")
    | model
    | StrOutputParser()
)
chain2 = (
    ChatPromptTemplate.from_template("讲一个关于{topic}的俏皮话。")
    | model
    | StrOutputParser()
)

# todo RunnableParallel 构造并行链对象
parallel_chain = RunnableParallel({
    "chain1": chain1,
    "chain2": chain2
})

# 输入数据
input_data = {"topic": "程序员"}
# 启动并行链
result = parallel_chain.invoke(input_data)

print(f"【输入】: {input_data}")
print("【最终输出】:")
# 结果是一个字典，包含了所有子流水线的输出
print(result) # {'chain1': ..., 'chain2': ...}