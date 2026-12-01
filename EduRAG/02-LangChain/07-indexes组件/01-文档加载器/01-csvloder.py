from langchain_community.document_loaders import CSVLoader
"""
name,age,gender,hobby
王梓涵,25,男,"吃饭,rap"
刘若曦,22,女,"睡觉,rap"
陈俊宇,20,男,"吃饭,rap"
赵思瑶,28,女,"睡觉,rap"
黄浩然,15,男,"吃饭,rap"
林雨桐,20,女,"唱跳,rap"
周博文,20,男,"吃饭,rap"
吴诗琪,24,女,"吃饭,rap"
马子轩,22,男,"睡觉,rap"
孙悦然,27,女,"吃饭,rap"
"""
loader = CSVLoader(
    file_path="./stu.csv",
    csv_args={
        # 指定分隔符
        "delimiter": ",",
        # 文本中的引号是单引号还是双引号
        "quotechar": '"', # 文档中是双引号，这里就写双引号
        # 如果数据原本有表头，就不要下面的代码，如果没有可以使用
        "fieldnames": ['name', 'age', 'gender', '爱好']
    },
    encoding="utf8"  # 指定编码为UTF-8
)

# 批量加载 BaseLoader().load() -> 列表 [Document, Document, ...]
documents = loader.load()
print(documents)

print('=================================================')
print(documents[0].page_content)

print('*'*20)
# 懒加载  BaseLoader().lazy_load()  返回迭代器 [Document]
loader_gen = loader.lazy_load()
first_doc_obj = next(loader_gen)
print(first_doc_obj.page_content)
for document in loader_gen:
    print(document.page_content)