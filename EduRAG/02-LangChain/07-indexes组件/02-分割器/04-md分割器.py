from langchain_text_splitters import MarkdownHeaderTextSplitter

# 手动指定分割规则
headers_to_split_on = [
    ("#", "Header A"),
    ("##", "Header B"),
    ("###", "Header C"),
]

markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)

# markdown_text = "# Header 1\nSome text\n## Header 2\nMore text\n### Header 3\nEven more text"

markdown_text = """
# Header 1\nSome text\n## Header 2\nMore text\n### Header 3\nEven more text
# Header 1\nSome text\n## Header 2\nMore text\n### Header 3\nEven more text
"""



docs = markdown_splitter.split_text(markdown_text)
print(docs)

for doc in docs:
    print(doc.metadata)
    print(doc.page_content)

print('*'*20)




from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_text_splitters import MarkdownTextSplitter

# 默认single模式
file_path = "./1.md"
loader_unstructured = UnstructuredMarkdownLoader(file_path)
docs_list = loader_unstructured.load()
print(docs_list)

# 切割器
markdown_splitter = MarkdownTextSplitter(
    chunk_size=10, chunk_overlap=2
)
# todo 是split_documents() 不是 split_text()
docs = markdown_splitter.split_documents(docs_list)
print(docs)

for doc in docs:
    print('-'*10)
    print(doc)