import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv



load_dotenv()
# 创建模型对象
model = ChatOpenAI(
    base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    model='qwen-plus',
    openai_api_key=os.environ.get('AliApiKey'),
)