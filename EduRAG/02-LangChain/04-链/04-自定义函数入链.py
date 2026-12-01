import os
api_key=os.environ.get("AliApiKey")
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate

model = ChatTongyi(model="qwen3.7-max", api_key=api_key)
prompt = ChatPromptTemplate.from_template(
    "你是个诗人，基于{input}写首20字以内的诗"
)
# 【自定义函数】
def print_full_prompt(prompt_value):
    print("=== 完整提示词 ===")
    print(prompt_value)  # 打印完整提示词对象
    print("=================\n")
    return prompt_value  # 必须返回，才能继续传给LLM模型

# 组装链：模板 → 自定义函数 → LLM
chain = prompt | print_full_prompt | model

result = chain.invoke({"input": "蔡徐坤"})
print(result.content)