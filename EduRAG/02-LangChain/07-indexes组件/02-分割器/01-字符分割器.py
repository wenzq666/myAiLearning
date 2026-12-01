from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

# 创建分词器
# separator参数指的是分割的分隔符
# chunk_size指的是分割出来的每个块的大小，字符的数量
# chunk_overlap指的是每个块之间重叠的大小，字符的数量
text_splitter = CharacterTextSplitter(
    separator=" ", # 分隔符: 空格符
    chunk_size=5, # 每个文本块大小 最多5个字符
    chunk_overlap=1 # 块之间 重叠1个字符
)

# 一句话分割 split_text(字符串)==>字符串列表
result1 = text_splitter.split_text("a b c d e f")
print(f'result1--->{result1}') # ['a b c', 'c d e', 'e f']

# 多句话分割 create_documents([str])==>Document列表
result2 = text_splitter.create_documents(["a b c d e f", "e f g h"])
print(f'result2--->{result2}')

# 多文档分割 split_documents([Document])==>Document列表
result3 = text_splitter.split_documents([Document(page_content="a b c d e f", metadata={"id": "1"})])
print(f'result3--->{result3}')