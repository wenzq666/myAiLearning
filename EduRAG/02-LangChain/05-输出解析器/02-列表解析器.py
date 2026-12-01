import os
from langchain_community.chat_models import ChatTongyi
from langchain_core.output_parsers import CommaSeparatedListOutputParser
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv



load_dotenv()
api_key=os.environ.get("AliApiKey")

# 实例化模型
model = ChatTongyi(model="qwen-plus", api_key=api_key)

# 创建列表解析器：将model的结果转换为list
parser = CommaSeparatedListOutputParser()
# 创建格式说明
format_instructions = parser.get_format_instructions()
print(format_instructions)

# 创建带格式说明的提示模板
prompt = ChatPromptTemplate.from_template(
    "用中文列出{topic}的五个最重要特点。\n{format_instructions}"
)

# 组装链
chain = prompt | model | parser

# 调用链
result = chain.invoke({
    "topic": "大模型",
    "format_instructions": format_instructions
})
print(result)
print(type(result))