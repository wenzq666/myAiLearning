import os
api_key=os.environ.get("AliApiKey")
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate
from dotenv import load_dotenv



load_dotenv()

# 示例的模板
example_template = PromptTemplate.from_template("单词：{word}, 反义词：{antonym}")
# 示例的动态数据注入 要求是list内部套字典
examples_data = [
    {"word": "大", "antonym": "小"},
    {"word": "上", "antonym": "下"},
]
# 构建 少量示例提示词模板
few_shot_template = FewShotPromptTemplate(
    # 前缀：示例之前的提示词
    prefix="告知我单词的反义词，我提供如下的示例：",
    # 示例数据的模板
    example_prompt=example_template,
    # 示例的数据（用来注入动态数据的），list内套字典
    examples=examples_data,
    # 后缀示例之后的提示词
    suffix="基于前面的示例告知我，{input_word}的反义词是？",
    # 在前缀prefix或后缀suffix中所需要注入的变量名，可多个
    input_variables=['input_word']
)

# 组装提示词，注意这里用的不是format，而是invoke
prompt_text = few_shot_template.invoke(input={"input_word": "左"}).to_string()
print(prompt_text)


print('*'*10)


from langchain_openai import ChatOpenAI
# 创建模型对象
model = ChatOpenAI(
    base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    model='qwen-plus',
    openai_api_key=os.environ.get('AliApiKey'),
)
# 通过模型对象，传入完整的提示词，获取结果
res = model.invoke(input=prompt_text)
print(res)

