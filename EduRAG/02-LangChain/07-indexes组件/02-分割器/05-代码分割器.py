from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

# 示例python代码
code_text = """
# 全局变量
PI = 3.14
NAME = "test"

class Calc:
    def add(self,a,b):
        return a+b
    def sub(self,a,b):
        return a-b

def mul(a,b):
    return a*b
"""

# 生成Python代码分割器（替代旧CodeTextSplitter）
code_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=100,
    chunk_overlap=10
)

# 分割
chunks = code_splitter.split_text(code_text)

for idx, chunk in enumerate(chunks):
    print(f"====={idx+1}=====")
    print(chunk)