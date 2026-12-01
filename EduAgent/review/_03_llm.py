import asyncio
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage

llm = init_chat_model(
    model="deepseek-v4-pro",
    model_provider="openai",
    api_key="sk-93fe55c1251d4fd8ad63f1ab2a7f81e2",
    base_url="https://api.deepseek.com/v1",
    temperature=0,
)

# async def main():
#     messages = [
#         SystemMessage(content="你是一位专业的 Python 讲师，用一句话回答。"),
#         HumanMessage(content="什么是装饰器？"),
#     ]
#     response = await llm.ainvoke(messages)    # 异步调用，返回一个 AIMessage
#     print(response.text)                       # 用 .text 取出文本（属性，不加括号！）
#
# asyncio.run(main())



async def main():
    messages = [HumanMessage(content="说一段相声")]
    async for chunk in llm.astream(messages):   # 逐块接收
        print(chunk.text, end="", flush=True)    # 拼接打印，形成打字机效果

asyncio.run(main())

