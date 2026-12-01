import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatTongyi
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv



load_dotenv()
api_key=os.environ.get("AliApiKey")

# 实例化模型
model = ChatTongyi(model="qwen-plus", api_key=api_key)

# 自定义数据结构
class Movie(BaseModel):
    # 规定字段，以及字段描述
    title: str = Field(description="电影标题")
    director: str = Field(description="导演姓名")
    year: int = Field(description="上映年份")
    genre: list[str] = Field(description="电影类型")
    rating: float = Field(description="评分（1-10）")

# 创建Pydantic解析器
pydantic_parser = PydanticOutputParser(pydantic_object=Movie)

# 创建 格式说明 对象
format_instructions = pydantic_parser.get_format_instructions()
print(format_instructions)
print("=" * 50)

# 提示词模板
pydantic_prompt = ChatPromptTemplate.from_template(
    "生成一部{genre}电影的信息，要求是真实的国产电影。电影信息的模板是：{format_instructions}"
)

# 组链
pydantic_chain = pydantic_prompt | model | pydantic_parser

# 调用链
movie_data = pydantic_chain.invoke({
    "genre": "喜剧",
    "format_instructions": format_instructions
})
print(movie_data) # 自定义的<class '__main__.Movie'>对象
print(type(movie_data))

# pydantic_chain最后调用PydanticOutputParser解析器
# PydanticOutputParser继承了JsonOutputParser
print(movie_data.model_dump()) # 转字典
print(movie_data.model_dump_json(ensure_ascii=False)) # 转json字符串