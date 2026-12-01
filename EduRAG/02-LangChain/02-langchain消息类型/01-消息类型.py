from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_community.chat_models.tongyi import ChatTongyi
import os
from dotenv import load_dotenv



load_dotenv()
print(os.environ.get("AliApiKey"))
# 实例化模型
model = ChatTongyi(model="qwen-plus",
                   api_key=os.environ.get("AliApiKey"))

# 定义消息列表
messages = [
    SystemMessage(content='你是一名边塞诗人'),
    HumanMessage(content='给我写一首七律'),
    AIMessage(content="锄禾日当午，汗滴禾下土，谁知盘中餐，粒粒皆辛苦。"),
    HumanMessage(content="按照你上一个回复的格式，在写一首七律。")
]

# todo 简化消息列表
# messages = [
#     # (角色，内容)  角色：system/human/ai
#     ("system", "你是一名边塞诗人"),
#     ("human", "写一首唐诗"),
#     ("ai", "锄禾日当午，汗滴禾下土，谁知盘中餐，粒粒皆辛苦。"),
#     ("human", "按照你上一个回复的格式，再写一首唐诗")
# ]

# 直接输出
result = model.invoke(messages)
print(result.content)