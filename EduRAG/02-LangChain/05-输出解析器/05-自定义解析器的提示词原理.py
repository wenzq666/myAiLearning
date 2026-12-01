from langchain_core.output_parsers import BaseOutputParser
from typing import Dict, Any
from langchain_core.prompts import ChatPromptTemplate
import os
api_key=os.environ.get("AliApiKey")
from langchain_community.chat_models import ChatTongyi

# 实例化模型
model = ChatTongyi(model="qwen3.7-max", api_key=api_key)

# 自定义类，继承BaseOutputParser
# 重写 get_format_instructions 和 parse 函数
class CustomKeyValueParser(BaseOutputParser[Dict[str, Any]]):
    def get_format_instructions(self) -> str:
        """提供格式指导给模型，补充提示词"""
        return """请以'键: 值'的格式返回信息，每行一个键值对。
                例如：
                名称: 爱因斯坦
                职业: 物理学家
                贡献: 相对论"""

    def parse(self, text: str) -> Dict[str, Any]:
        """从文本中解析键值对，解析形如'key: value'的文本，返回字典"""
        result_dict = {}
        lines = text.strip().split('\n')

        for line in lines:
            if ':' in line:
                key, value = line.split(':', 1)
                result_dict[key.strip()] = value.strip()

        return result_dict

# 使用自定义解析器
custom_parser = CustomKeyValueParser()

custom_prompt = ChatPromptTemplate.from_template(
    "提供关于{person}的基本信息。信息格式为 {format_instructions}"
)

# 组合组件
custom_chain = custom_prompt | model | custom_parser
"""
1. model.invoke() → 返回一段纯文本：
"
姓名: 蔡徐坤
职业: 歌手、音乐制作人
代表作: 情人
"
2. custom_parser.parse(返回的文本) → 返回 字典
    调用重写的parse方法
"""

# 调用模型
result = custom_chain.invoke({
    "person": "蔡徐坤",
    "format_instructions": custom_parser.get_format_instructions()
})
print(result)
print(type(result))