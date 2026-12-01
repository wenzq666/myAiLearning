import requests
from langchain_core.tools import tool
from langchain.agents import create_agent
import os
api_key = os.environ.get("AliApiKey")
from langchain_community.chat_models import ChatTongyi

# 模型
model = ChatTongyi(model='qwen3.7-max', api_key=api_key)

# 智能体工具函数
# 大模型会识别工具函数中注释、description参数
@tool(description="查询天气")
def get_weather(city) -> str:
    """查询指定城市的实时天气情况。
    参数:
        city (str): 城市名称，例如 '郑州', '北京', 'Shanghai'。
    """
    return requests.get(f"https://wttr.in/{city}?format=3").text

# 构造智能体对象
agent = create_agent(
    model=model, # 智能体的大脑LLM
    tools=[get_weather],  # 向智能体提供工具函数名列表
    system_prompt="你是一个聊天助手，可以回答用户问题。", # 身份
)

# 获取结果 'messages' 固定参数
res = agent.invoke({"messages": [
    {"role": "user", "content": "明天哈尔滨的天气如何？"},
]})

# 输出结果
for msg in res["messages"]:
    # type(msg).__name__ ：HumanMessage、AIMessage、ToolMessage、AIMessage
    print(type(msg).__name__, '==>', msg.content)