from langchain_community.document_loaders import TextLoader

loader = TextLoader(
    file_path="./123.txt",
    encoding='utf8'
)
docs = loader.load()
print(len(docs))
print(docs) # [Document]
print(docs[0].page_content)