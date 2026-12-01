import os

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_models.tongyi import ChatTongyi

from dotenv import load_dotenv



load_dotenv()
api_key=os.environ.get("AliApiKey")
# 创建聊天对话提示词模板
chat_prompt_template = ChatPromptTemplate.from_messages([
        ("system", "你是一个边塞诗人，可以作诗。"),
        MessagesPlaceholder("history"), # 历史对话消息对象占位
        ("human", "请再来一首唐诗"),
])
# 历史聊天对话消息列表
history_data = [("human", "你来写一个唐诗"),
                ("ai", "床前明月光，疑是地上霜，举头望明月，低头思故乡"),
                ("human", "好诗再来一个"),
                ("ai", "锄禾日当午，汗滴禾下锄，谁知盘中餐，粒粒皆辛苦")]
# 创建模型对象
model = ChatTongyi(model="qwen-plus", api_key=api_key,streaming=True)

# 创建链对象：chat_prompt_template的输出作为model的输入
chain = chat_prompt_template | model

# 传入历史消息列表，链对象调用invoke方法直接输出
res = chain.invoke({"history": history_data})
print(res.content)

# 传入历史消息列表，链对象通过stream方法流式输出
for chunk in chain.stream({"history": history_data}):
    print(chunk.content, end="|", flush=True)