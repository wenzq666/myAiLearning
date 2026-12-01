
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 文档对象
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(
    file_path="./1.pdf",
    # 默认是page模式，每个页面形成一个Document文档对象
    # single模式，不管有多少页，只返回1个Document对象
    # mode="single",
    mode="page",
    # password="123456" # pdf文件密码
)
doc = loader.load()

# 分割器对象
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,         # 分段的最大字符数
    chunk_overlap=50,       # 分段之间允许重叠字符数
    # 文本自然段落分隔的依据符号
    separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
    length_function=len,    # 统计字符的依据函数
)

# 获取分割后的文档对象
split_docs = splitter.split_documents(doc)
print(len(split_docs), type(split_docs))
for doc in split_docs:
    print("="*20, type(doc))
    print(doc)
    print("="*20)