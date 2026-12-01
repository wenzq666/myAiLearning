import os
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch
from dotenv import load_dotenv



load_dotenv()
api_key=os.environ.get("AliApiKey")

model = ChatTongyi(model="qwen-plus", api_key=api_key)

# 两条链
chain1 = ChatPromptTemplate.from_template("{q}") | model
chain2 = ChatPromptTemplate.from_template("{q}") | model

# 自定义分支的判断函数
def if_func(input):
    ret = True if "编程" in input["q"] else False
    print(input, ret)
    # {'q': '啥是编程'} True
    # {'q': '中午吃啥'} False
    return ret

# 分支链对象
branch = RunnableBranch(
    # 条件函数，返回True则走第一个链，返回False则走第二个链
    (if_func, chain1), # if True ，执行chain1
    chain2 # else ，执行chain2
)

print(branch.invoke({"q":"啥是编程？20字以内回答,要求押韵"})) #走chain1
print(branch.invoke({"q":"中午吃啥？20字以内回答,要求押韵"})) #走chain2

# branch = RunnableBranch(
#     (if_func_1, chain1), # if
#     (if_func_2, chain2), # elif
#     chain3 # else
# )