import os
from langchain_community.chat_models import ChatTongyi
from dotenv import load_dotenv



load_dotenv()
api_key=os.environ.get("AliApiKey")

"""
运行前提：先开启redis（虚拟机）
    cd data_docker
    docker compose up -d
    [关闭虚拟机之前：docker compose down]
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

# todo 1：替换内存记忆 → Redis 记忆
# from langchain_core.chat_history import InMemoryChatMessageHistory
# 启用 Redis
from langchain_community.chat_message_histories import RedisChatMessageHistory

# trim_messages 实现消息裁剪
from langchain_core.messages import trim_messages

model = ChatTongyi(model="qwen-plus", api_key=api_key)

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

# todo 原内存 store 注释掉
# store = {}

# 滑动窗口大小：保留最近 2 轮对话
WINDOW_SIZE = 2

def get_history(session_id):
    """
    从 Redis 获取会话历史，自动创建
    完全替换原来的内存逻辑
    """
    # # 如果不存在就创建会话历史键值对
    # if session_id not in store:
    #     # session_id: InMemoryChatMessageHistory()
    #     store[session_id] = InMemoryChatMessageHistory()
    # # 获取完整历史
    # history = store[session_id]
    # todo 2. 直接从 Redis 获取/创建会话历史（自动持久化）
    history = RedisChatMessageHistory(
        session_id=session_id,  # 会话ID
        # url="redis://ip:port/数据库id"
        # url="redis://localhost:6379/0",  # 无密码
        # url="redis://:密码@ip:port/数据库id"
        url="redis://:123456@192.168.88.128:6379/0", # 有密码
        ttl=3600 * 24 * 7  # 记忆保留7天（可选参数）
    )

    # 裁剪历史消息长度
    # 截取最近 WINDOW_SIZE 轮 → 实现窗口记忆！
    # messages = history.messages[-WINDOW_SIZE:]
    # todo trim_messages 精确裁剪
    messages = trim_messages(
        # 历史消息列表 InMemoryChatMessageHistory().messages
        messages=history.messages,
        max_tokens=WINDOW_SIZE, # 窗口大小，轮数
        strategy="last",       # 从尾部保留、删掉最早消息 # 策略
        # strategy="first",        # 从头部保留、删掉最早消息 # 策略
        token_counter=len,     # 按消息条数计数（按轮数） # 计数器
        start_on="human",      # 以人类消息为一轮起点 # 起点
        include_system=False # 裁剪历史时，不把 system 提示词算进 “消息条数”
    )

    # 清空 Redis 历史，只塞裁剪后的最新消息
    history.clear()
    history.add_messages(messages)

    return history

# 带记忆的增强链
conversation_chain = RunnableWithMessageHistory(
    base_chain,
    get_history,
    input_messages_key="input",
    history_messages_key="chat_history"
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

    # todo 查看redis存储的会话历史
    import redis, json
    client = redis.Redis(
        host='192.168.88.128', port=6379,
        password="123456", db=0,
        decode_responses=True
    )
    print(client.keys("*"))
    msg_list = client.lrange("message_store:user_001", 0, -1)
    print(msg_list)
    for idx, msg in enumerate(msg_list):
        print('*'*20)
        msg_dict = json.loads(msg)
        print(f'第{idx + 1}条消息：')
        print(f'{msg_dict["type"]}: {msg_dict["data"]["content"]}')