import os
api_key=os.environ.get("AliApiKey")
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_experimental.text_splitter import SemanticChunker

# 本地文本文档嵌入模型
model = DashScopeEmbeddings(
    model='text-embedding-v4',
    # 注意api_key参数名称是dashscope_api_key！
    dashscope_api_key=os.environ.get("AliApiKey")
)

# 语义分割器对象
text_splitter = SemanticChunker(
     embeddings=model,
     # 分段阈值类型：百分位
     breakpoint_threshold_type='percentile',
     # 更低的百分位会更“积极”地切分（数值越小 => 切得越多）
     breakpoint_threshold_amount=90.0,
     # 句子拆分正则为同时识别中、英文终结符
     sentence_split_regex=r'(?<=[。！？.!?])\s*',
     # 每个切分后片段（chunk）至少要有多少个字符
     min_chunk_size=10
    )

text = """
人工智能正在快速发展，尤其是大语言模型的应用，正在改变人类的工作方式。
它们可以帮助人们进行写作、代码生成、甚至是科研探索。
相比之下，新能源的发展同样重要。
电动车和太阳能正在逐渐替代传统能源，减少碳排放，对全球环境保护至关重要。
"""

docs = text_splitter.split_text(text)
for i, d in enumerate(docs):
     print(f"------ Chunk {i+1} ------")
     print(d.strip())
     print()