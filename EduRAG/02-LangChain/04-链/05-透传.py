import os

from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from dotenv import load_dotenv



load_dotenv()
api_key=os.environ.get("AliApiKey")

model = ChatTongyi(model="qwen-plus", api_key=api_key)

# 提示词模板（需要两个变量：topic 和 word）
prompt = ChatPromptTemplate.from_template("用{word}形容{topic}")

def get_word(invoke_input):
    print(invoke_input)
    return "帅气逼人"

# 核心：RunnablePassthrough 透传
# 作用：把上游的输入，原封不动往下传递 + 合并数据
chain = (
    {   # 原样透传整个输入里的 "topic"
        "topic": RunnablePassthrough(), # 蔡徐坤
        "word": get_word, # 函数名称
     }
    | prompt
    | model
)

# 调用时只传 topic，而 word 则由链里生成
result = chain.invoke("蔡徐坤")
print(result.content)