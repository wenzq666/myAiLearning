from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_ollama.chat_models import ChatOllama

# 创建字符串输出解析器，作用：可以将AIMessage转换为str
parser = StrOutputParser()
# 模型
# model = ChatOllama(model="qwen3:8b")
model = ChatOllama(model="deepseek-r1:1.5b")
# 提示词模板
prompt = PromptTemplate.from_template(
    "我邻居姓：{lastname}，刚生了{gender}，请起名，仅告知我名字无需其它内容。"
)

# chain = prompt | model | model
# res = chain.invoke({"lastname": "张", "gender": "女儿"})
# print(res.content)
"""报错：ValueError: 
Invalid input type <class 'langchain_core.messages.ai.AIMessage'>. 
Must be a PromptValue, str, or list of BaseMessages.
原因：model输出的是AIMessage类型，但model本身只能接收：
Must be a PromptValue, str, or list of BaseMessages.
"""
# 解析器入链
chain = prompt | model | parser | model
res = chain.invoke({"lastname": "张", "gender": "女儿"})
print(res.content)
# 直接输出str
print('*'*10)
chain = prompt | model | parser | model | parser
res: str = chain.invoke({"lastname": "张", "gender": "女儿"})
print(res)
print(type(res))
# <class 'langchain_core.messages.base.TextAccessor'>
# langchain_core.messages.base.TextAccessor 这个类直接继承 str类型！
from langchain_core.messages.base import TextAccessor