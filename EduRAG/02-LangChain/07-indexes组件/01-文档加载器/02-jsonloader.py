from langchain_community.document_loaders import JSONLoader
"""
{
    "name": "周杰轮",
    "age": 11,
    "hobby": ["唱", "跳", "RAP"],
    "other": {
        "addr": "深圳",
        "tel": "12332112321"
    }
}
"""
loader = JSONLoader(
    file_path="./stu.json",
    jq_schema=".", # jq语法
    text_content=False
)
document_list = loader.load()
print(document_list) # [Document]
print(document_list[0].page_content) # [Document]

# print('*'*20)
# """
# {"name": "周杰轮", "age": 11, "gender": "男"}
# {"name": "蔡依临", "age": 12, "gender": "女"}
# {"name": "王力鸿", "age": 11, "gender": "男"}
# """
# loader = JSONLoader(
#     file_path="./stu.jsonl",
#     jq_schema=".name", # jq语法
#     # 是否为一个JSONLines文件（每一行都是一个独立的标准JSON）
#     json_lines=True,
#     # text_content=False 不要文字，只要图片、表格、附件
#     # text_content=True 文字 + 非文本内容都要【默认】
#     text_content=False
# )
# document_list = loader.load()
# print(document_list) # [Document]
# for i in document_list:
#     print(i.page_content)