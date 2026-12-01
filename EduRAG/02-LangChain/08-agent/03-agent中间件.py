import requests
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import (before_agent, after_agent,
                                         before_model, after_model,
                                         wrap_model_call, wrap_tool_call)
from langchain_core.tools import tool
from langgraph.runtime import Runtime

import os
from langchain_community.chat_models.tongyi import ChatTongyi
from dotenv import load_dotenv

load_dotenv()
api_key=os.environ.get("AliApiKey")

# 模型
model = ChatTongyi(model='qwen-plus', api_key=api_key)

@tool(description="查询天气，传入城市名称字符串，返回字符串天气信息")
def get_weather(city) -> str:
    return requests.get(f"https://wttr.in/{city}?format=3").text


""" 自定义中间件
1. agent执行前 before_agent
2. agent执行后 after_agent
3. model执行前 before_model
4. model执行后 after_model
    上述4个中间件必须传入2个参数：
        state: AgentState类型，保存业务可变状态（对话、数据）
        runtime: Runtime类型，单次执行运行时环境（运行参数、依赖、线程信息）
5. 工具在其中执行 wrap_tool_call 
6. 模型在其中执行 wrap_model_call
    上述2个中间件必须传入2个参数：
        request 工具、模型 发起调用时的“请求包”
            工具调用：包含 tool_name, tool_args, state, runtime
            模型调用：包含 messages, kwargs, state, runtime
        handler 工具、模型的具体函数定义（函数对象、函数名）
"""
@before_agent
def log_before_agent(state: AgentState, runtime: Runtime) -> None:
    # agent执行前会调用这个函数并传入state和runtime两个对象
    print(f"[before agent]agent启动，并附带{len(state['messages'])}消息")

@after_agent
def log_after_agent(state: AgentState, runtime: Runtime) -> None:
    print(f"[after agent]agent结束，并附带{len(state['messages'])}消息")

@before_model
def log_before_model(state: AgentState, runtime: Runtime) -> None:
    print(f"[before_model]模型即将调用，并附带{len(state['messages'])}消息")

@after_model
def log_after_model(state: AgentState, runtime: Runtime) -> None:
    print(f"[after_model]模型调用结束，并附带{len(state['messages'])}消息")

@wrap_model_call
def model_call_hook(request, handler):
    print("[wrap_model_call]模型调用中")
    return handler(request) # 模型执行完毕这个函数才结束

@wrap_tool_call
def monitor_tool(request, handler):
    print(f"[wrap_tool_call]工具执行中：{request.tool_call['name']}")
    print(f"[wrap_tool_call]工具执行传入参数：{request.tool_call['args']}")
    return handler(request) # 工具函数执行之后这个函数才结束

agent = create_agent(
    model=model,
    tools=[get_weather],
    middleware=[
        log_before_agent, log_after_agent,
        log_before_model, log_after_model,
        model_call_hook, monitor_tool
    ]
)

res = agent.invoke({"messages": [{"role": "user", "content": "郑州今天的天气如何呀，如何穿衣"}]})
# 输出结果
for msg in res["messages"]:
    # type(msg).__name__ ：HumanMessage、AIMessage、ToolMessage、AIMessage
    print(type(msg).__name__, '==>' ,msg.content)