
from langchain_text_splitters import CharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_text_splitters import MarkdownTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

"""
1. 重要的分割参数：
chunk_size 块大小，太大会超出模型输入限制、稀释语义，太小丢失上下文语义
chunk_overlap 重叠度，保持语义连贯，设置为 chunk_size 的 10%~20%
只要有chunk_size参数，分割逻辑都是最大不能超过该参数值

2. 分割函数区分：
split_text 分割str
split_documents 分割[Document]

3.1 普通字符串分割器 
指定一个分隔符
from langchain_text_splitters import CharacterTextSplitter

3.2 递归字符串分割器
按指定的分隔符列表，从左到右依次递归，直到符合chunk_size参数的大小
from langchain_text_splitters import RecursiveCharacterTextSplitter

3.3 语义分割器
语义切分要指定向量模型
langchain_experimental.text_splitter import SemanticChunker

3.4 md分割器
from langchain_text_splitters import MarkdownHeaderTextSplitter
    要手动指定分隔符，以及对应的metadata元数据
from langchain_text_splitters import MarkdownTextSplitter
    自动按md文档层级

3.5 代码分割器
特殊的递归字符分割器，要指定语言，比如language=Language.PYTHON
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
"""