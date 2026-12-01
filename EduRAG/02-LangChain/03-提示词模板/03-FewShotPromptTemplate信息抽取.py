import os
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate

# 示例模板：定义每个示例的展示格式
example_template = PromptTemplate.from_template(
    "文本：{input_text}\n抽取结果：{output}"
)

# 两个示例数据
# 注意：output中的JSON大括号需要双写 {{ 和 }}，否则Python的str.format会把它们误当成变量占位符
examples_data = [
    {
        "input_text": "MacBookPro 高效节能，性能强大，适合牛马工作使用",
        "output": '{{"产品名称": "MacBookPro", "产品卖点": "高效节能，性能强大"}}'
    },
    {
        "input_text": "联想笔记本拥有 RTX4060 独立显卡，畅玩游戏，丝滑流畅",
        "output": '{{"产品名称": "联想笔记本", "产品卖点": "畅玩游戏，丝滑流畅"}}'
    },
]

# 构建 FewShotPromptTemplate
few_shot_template = FewShotPromptTemplate(
    # 前缀：告诉模型要做什么任务
    prefix="从产品描述文本中，抽取出'产品名称'和'产品卖点'，以JSON格式输出。以下是示例：",
    # 示例的格式化模板
    example_prompt=example_template,
    # 示例数据
    examples=examples_data,
    # 后缀：目标文本，让模型对这段文本做同样的抽取
    suffix="文本：{target_text}\n抽取结果：",
    # 后缀中需要注入的变量
    input_variables=['target_text']
)

# 组装提示词
target = "华为 MatepadPro，高清大屏，长效续航，你的好帮手。"
prompt_text = few_shot_template.invoke(input={"target_text": target}).to_string()
print("=" * 50)
print("组装后的完整提示词：")
print("=" * 50)
print(prompt_text)
print("=" * 50)

# 调用模型
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    model='qwen3.7-max',
    openai_api_key=os.environ.get('AliApiKey'),
)

res = model.invoke(input=prompt_text)
print("模型输出结果：")
print(res.content)
