# test_llm_factory.py（项目根目录）
from pydantic import BaseModel, Field
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from backend.core.llm_factory import LLMFactory, get_structured_llm

# ① 按类型拿到模型实例
llm = LLMFactory.get_llm("qa")
print("① 是 BaseChatModel:", isinstance(llm, BaseChatModel), "|", type(llm).__name__)

# ② 相同参数有缓存，返回同一实例
print("② 缓存命中(同一实例):", LLMFactory.get_llm("qa") is llm)

# ③ 未知 agent_type 会报错
try:
    LLMFactory.get_llm("not_exist")
except ValueError as e:
    print("③ 未知类型报错:", str(e)[:38], "...")

# ④ 结构化输出：绑定 Pydantic，返回 Runnable
class Demo(BaseModel):
    name: str = Field(description="姓名")
print("④ 结构化模型是 Runnable:", isinstance(LLMFactory.get_structured_llm("resume", Demo), Runnable))

# ⑤ 清空缓存
LLMFactory.clear_cache()
print("⑤ clear_cache 后缓存为空:", len(LLMFactory._instances) == 0)


# test_llm_call.py（项目根目录，需要真实 DEEPSEEK_API_KEY）
import asyncio
from langchain_core.messages import HumanMessage, SystemMessage
from backend.core.llm_factory import get_llm

# async def main():
#     llm = get_llm("qa")                                   # 通过工厂拿模型
#     resp = await llm.ainvoke([HumanMessage(content="用一句话介绍 Python")])
#     print("DeepSeek 回复:", resp.text)                     # .text 取文本（回顾 2.3）
#
# asyncio.run(main())


class PersonInfo(BaseModel):
    name: str = Field(description="姓名")
    age:  int = Field(description="年龄（整数）")
    city: str = Field(description="所在城市")




messages = [
        SystemMessage(content="你负责从文本中抽取人物信息。"),
        HumanMessage(content="我叫小明，今年 25 岁，住在上海。"),
    ]


async def main():
    structured_llm = get_structured_llm("qa", PersonInfo)
    result:PersonInfo = await structured_llm.ainvoke(messages)
    print(type(result))
    print(result.name)

asyncio.run(main())