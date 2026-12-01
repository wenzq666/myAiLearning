from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(
    file_path="./1.pdf",
    # 默认是page模式，每个页面形成一个Document文档对象
    # single模式，不管有多少页，只返回1个Document对象
    # mode="single",
    mode="page",
    # password="123456" # pdf文件密码
)

# loader = PyPDFLoader(file_path="../../data_and_model/data/langchian_data/pdf1.pdf")

i = 0
for doc in loader.lazy_load():
    i += 1
    print(doc)
    print("="*20, i)