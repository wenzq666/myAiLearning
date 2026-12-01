from langchain_community.document_loaders import DirectoryLoader, TextLoader

# 1. 指定包含多个 .pdf 文件的目录路径
# windows路径符号是 \ 反斜线，所以需要用 r'xxxx' 来指定目录路径
directory_path = r"C:\Users\姚相宇\Desktop\Stady\郑州AI2期\01-edurag前置知识\02-langchain\07-indexes组件\01-文档加载器"

# 2. 创建一个 DirectoryLoader 实例
#    - 第一个参数是目录路径
#    - glob="**/*.txt" 参数告诉加载器只加载所有以 .txt 结尾的文件
#    - **/*.txt 表示递归搜索目录下的所有文件
#    - recursive=True 告诉加载器递归地搜索子目录
#    - loader_cls=TextLoader 指定使用 TextLoader 来处理这些 .txt 文件
#    - loader_kwargs={'encoding': 'utf-8'} 将参数传递给 TextLoader，确保使用正确的编码
loader = DirectoryLoader(
    directory_path,
    glob="**/*.txt",
    recursive=True,
    loader_cls=TextLoader,
    loader_kwargs={'encoding': 'utf-8'}
)

# 3. 调用 load() 方法，批量加载所有匹配的文档
documents = loader.load()

print(f"成功批量加载了 {len(documents)} 个 .txt 文件。")

# 您可以查看第一个加载的文档
if documents:
    # print("第一个文档的内容: ")
    # print(documents[0].page_content)
    print("第一个文档的元数据: ")
    print(documents[0].metadata)


