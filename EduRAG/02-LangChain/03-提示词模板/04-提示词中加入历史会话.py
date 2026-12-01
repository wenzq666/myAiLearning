import importlib
module_path = "02-LangChain.get_llm"
get_llm_module = importlib.import_module(module_path)
model = get_llm_module.model
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# 创建 ChatPromptTemplate 历史会话提示词模板对象
chat_prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个边塞诗人，可以作诗。"),
        MessagesPlaceholder("history"), # 组装完整提示词时，需要注入history
        ("human", "请再来一首唐诗"),
    ]
)
# 历史对话消息列表
history_data = [
    ("human", "你来写一个唐诗"),
    ("ai", "床前明月光，疑是地上霜，举头望明月，低头思故乡"),
    ("human", "好诗再来一个"),
    ("ai", "锄禾日当午，汗滴禾下锄，谁知盘中餐，粒粒皆辛苦"),
]

# 构造 并获得 完整的提示词 字符串
# invoke({"history": history_data}) 注入历史消息
# 这里的history对应的是MessagesPlaceholder("history")
prompt_text = chat_prompt_template.invoke({"history": history_data}).to_string()
print(prompt_text)
print('*'*10)

# 通过模型对象，传入完整的提示词，获取结果
res = model.invoke(input=prompt_text)
print(res, type(res))