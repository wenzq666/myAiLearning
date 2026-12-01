import os
api_key=os.environ.get("AliApiKey")
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import trim_messages

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

model = ChatTongyi(model="qwen3.7-max", api_key=api_key)

# 提示词模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "统计对话中所有人的宠物总数，不能只算单个人。"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

# 调试打印 Prompt
def print_prompt(full_prompt):
    print("="*20, '\n', full_prompt.to_string(), '\n', "="*20)
    return full_prompt

# 基础链
base_chain = prompt | print_prompt | model | StrOutputParser()

# 全局会话存储
store = {} # {session_id:..., session_id:...}
# 滑动窗口大小：只保留最近 2 轮对话（人类+AI算 1 轮）
WINDOW_SIZE = 2

def get_history(session_id):
    """ 获取窗口大小的历史会话，没有就创建
    :param session_id:
    :return: InMemoryChatMessageHistory对象
    """
    # 如果不存在就创建会话历史键值对
    if session_id not in store:
        # session_id: InMemoryChatMessageHistory()
        store[session_id] = InMemoryChatMessageHistory()
    # 获取完整历史
    history = store[session_id]
    # 截取最近 WINDOW_SIZE 轮 → 实现窗口记忆！
    # messages = history.messages[-WINDOW_SIZE:]
    messages = trim_messages(
        messages=history.messages,
        max_tokens=WINDOW_SIZE,
        strategy="last",
        token_counter=len,
        start_on="human",
        include_system=False,
    )

    # 清空并重新塞回去（只保留窗口范围内的内容）
    history.clear()
    history.add_messages(messages)

    return history

# 带记忆的增强链
conversation_chain = RunnableWithMessageHistory(
    base_chain, # 基础链
    get_history, # 获取会话历史函数名称
    input_messages_key="input", # 输入消息键名称
    history_messages_key="chat_history" # 会话历史消息键名称
)

if __name__ == '__main__':
    # 会话配置
    session_config = {
        "configurable": {"session_id": "user_001"}
    }

    # 测试多轮对话
    res = conversation_chain.invoke(
        input={"input": "小明有2个猫"},
        config=session_config
    )
    print("第1次执行：", res)

    res = conversation_chain.invoke(
        input={"input": "小刚有1只狗"},
        config=session_config
    )
    print("第2次执行：", res)

    res = conversation_chain.invoke(
        input={"input": "你没有猫狗"},
        config=session_config
    )
    print("第3次执行：", res)