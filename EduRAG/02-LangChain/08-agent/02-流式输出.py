from langchain_core.tools import tool
from langchain.agents import create_agent
import os
from langchain_community.chat_models import ChatTongyi
from dotenv import load_dotenv

load_dotenv()
api_key=os.environ.get("AliApiKey")

# 模型
model = ChatTongyi(model='qwen-plus', api_key=api_key)

@tool(description="获取股价，传入股票名称，返回字符串信息")
def get_price(name: str) -> str:
    return f"股票{name}的价格是20元"

@tool(description="获取股票信息，传入股票名称，返回字符串信息")
def get_info(name: str) -> str:
    return f"股票{name}，是一家A股上市公司，专注于IT职业教育。"

# 构造agent
agent = create_agent(
    model=model,
    tools=[get_price, get_info],
    system_prompt="你是一个智能助手，可以回答股票相关问题，记住请告知我思考过程，让我知道你为什么调用某个工具"
)

# 流式输出：以流式方式调用 Agent，实时获取返回结果
stream_result = agent.stream(
    # 输入参数：用户提问内容，包含角色和问题文本
    input={"messages": [
        {"role": "user", "content": "传智教育股价多少，并介绍一下"}
    ]},
    # todo 流式模式：values 表示每次返回最新的完整状态数据
    stream_mode="values"
)

# 遍历流式返回的每一个数据片段（chunk）
for chunk in stream_result:
    # todo 取出当前最新的一条消息（最后一条）
    # chunk['messages']
    # 是一个不断累积变长的历史消息列表，而[-1]
    # 是为了精准提取出当前这一步刚刚生成的最新内容
    latest_message = chunk['messages'][-1]
    """
    第1步：列表里只有 [用户提问]
    第2步：列表变成了 [用户提问, AI思考/调用工具]
    第3步：列表变成了 [用户提问, AI思考, 工具返回结果]
    第4步：列表变成了 [用户提问, AI思考, 工具返回结果, AI最终回答]
    当使用 stream_mode="values" 模式时，每次循环返回的 chunk 里都包含了完整的历史消息。
    """

    # 如果消息有内容，打印消息类型和内容
    if latest_message.content:
        print(
            type(latest_message).__name__,
            '：',
            latest_message.content
        )

    # 捕获可能出现的属性不存在异常，避免程序崩溃
    try:
        # 如果消息包含工具调用（如查股价、联网搜索）
        if latest_message.tool_calls:
            # 打印调用了哪些工具
            tools_name = [
                tc['name']
                for tc in latest_message.tool_calls
            ]
            print(f"工具调用： {tools_name}")
    except AttributeError as e:
        # 当对象没有 tool_calls 属性时，跳过不处理
        pass