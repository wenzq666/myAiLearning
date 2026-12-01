import os
api_key=os.environ.get("AliApiKey")
# from langchain_community.llms.tongyi import Tongyi
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv



load_dotenv()
# 创建提示词模板对象
prompt_template = PromptTemplate.from_template(
    "我的邻居姓{lastname}, 刚生了{gender}, 你帮我起个名字，简单回答。"
)
""" # 另外一种写法
template_str = '我的邻居姓{lastname}, 刚生了{gender}, 你帮我起个名字，简单回答。'
prompt_template = PromptTemplate(
    input_variables=['lastname', 'gender'],
    template=template_str)
"""
# 创建模型对象
# model = Tongyi(model="qwen3.7-plus", api_key=api_key)
# 实例化模型 = 创建一个可以调用 AI 的对象
model = ChatOpenAI(
    # 1. 大模型的接口地址（必须填对SDK掉用户配置）
    # 从这里获取 https://bailian.console.aliyun.com/cn-beijing?tab=api#/api/?type=model&url=3016807
    base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    # 2. 你要用的模型名称（阿里云通义千问）
    model='qwen-plus',
    # 3. API 密钥（你的账号密码）
    # api_key='sk-f*****************************k',
    # 从环境变量中获取密钥
    openai_api_key=os.environ.get('AliApiKey'),
    # 4. 最大生成字数（1000token ≈ 750汉字/英文单词）
    max_tokens=1000,
    # 5. 温度系数（控制回答随机性）
    # 0：最严谨、固定、不随机、适合问答 / 总结 / 任务
    # 0.7：平衡
    # 1.0：最发散、最有创意、适合写文案、故事、笑话
    temperature=0,
    streaming=False    # 是否流式输出
)
# todo 模型调用时传入完整提示词
# 获取完整提示词：提示词模板的format方法注入信息
prompt_text = prompt_template.format(lastname="张", gender="女儿")
# 通过模型对象，传入完整的提示词，获取结果
res = model.invoke(input=prompt_text)
print(res)

print('=========================================')
# todo 链式调用：模型调用时传入提示词模板所需参数
chain = prompt_template | model
res = chain.invoke(
    input={"lastname": "张", "gender": "女儿"}
)
print(res)