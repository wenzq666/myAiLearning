import os
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv



load_dotenv()
api_key=os.environ.get("AliApiKey")

# 创建所需的解析器
str_parser = StrOutputParser()
json_parser = JsonOutputParser()

# 模型创建
model = ChatTongyi(model="qwen-plus", api_key=api_key)

# 第一个提示词模板
first_prompt = PromptTemplate.from_template(
    "我邻居姓：{lastname}，刚生了{gender}，请帮忙起名字，并封装为JSON格式返回给我。"
    "要求key是name，value就是你起的名字，请严格遵守格式要求。"
)

# 第二个提示词模板
second_prompt = PromptTemplate.from_template(
    "姓名：{name}，请帮我解析含义。简短回答，限制50个字"
)

# 构建链
# chain = first_prompt | model | json_parser | second_prompt | model | str_parser
# """
# 1. first_prompt | model :
# {"lastname": "张", "gender": "女儿"} ==> "我邻居姓：{lastname}，刚生了{gender}，请帮忙起名...
# 2. json_parser | second_prompt :
# {name: 张悦霖} ==> "姓名：{name}，请帮我解析含义。"
# """
#
# for chunk in chain.stream({"lastname": "张", "gender": "女儿"}):
#     print(chunk, end="", flush=True)

chain = first_prompt | model
res = chain.invoke({"lastname": "张", "gender": "女儿"})
print(res)
print(res.content)
print(type(res.content))


print('*'*10)
chain = first_prompt | model | json_parser
# print(chain.invoke({"lastname": "张", "gender": "女儿"}))