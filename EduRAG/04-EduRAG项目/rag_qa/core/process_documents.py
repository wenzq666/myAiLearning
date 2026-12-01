""" TODO 为啥要切父块和子块？
一句话：检索要"准"，生成要"全"，这俩需求天然矛盾，父子块就是用来同时满足它们的。

打个比喻：你去图书馆找"Python装饰器的用法"。
如果整本书是一个大块，你搜"装饰器"，这本书确实命中了，但你得翻遍300页才能找到那2页相关内容——LLM也一样，塞进去1200字的块，真正有用的可能就中间那两句，其余全是噪音，模型容易被无关信息带偏。
如果每句话是一个小块，你搜"装饰器"，精准命中了那一句话，但这句话可能是"它还能带参数"——没有上下文，LLM根本不知道"它"是谁，回答出来前言不搭后语。

父子块就是折中方案：
子块（300字）：相当于书的"索引条目"。每个子块语义聚焦，生成的向量能精确代表这一小段在讲什么。用户问"装饰器怎么带参数"，300字的子块向量跟问题的余弦相似度会非常高，检索命中率极高。
父块（1200字）：相当于"那一整页的内容"。子块命中后，不拿子块去给LLM，而是把它所属的父块（完整上下文）送过去。LLM看到的是有前因后果的完整段落，回答自然连贯、不丢信息。

落到项目代码里的实际流程：

用户提问
  ➡️ 问题转向量
  ➡️ 拿向量去Milvus搜子块（300字，精准匹配）
  ➡️ 命中3个子块，可能来自2个不同的父块
  ➡️ 按parent_id去重，提取2个父块（1200字，完整上下文）
  ➡️ BGE-Reranker对父块重排序
  ➡️ 取Top-M父块塞进Prompt给LLM生成回答

实际意义总结就三点：

1. 检索精度——小块向量语义集中，不会被无关内容稀释，相似度打分更准。
2. 生成质量——大块上下文完整，LLM不会断章取义，回答有前因后果。
3. 去重省token——3个子块可能都属于同一个父块，去重后只送1个父块，避免重复内容浪费LLM的上下文窗口。

如果只用一种块大小，要么检索不准（块太大），要么回答不全（块太小）。父子块把"找得准"和"答得全"拆成两步各自优化，这就是它存在的核心意义。
"""

import os
from datetime import datetime
from base import Config, logger
from langchain_core.documents import Document

# todo 导入自定义的文档加载器和文档分割器
from rag_qa.edu_document_loaders import (
    OCRDOCLoader, OCRPDFLoader, OCRIMGLoader,
    OCRPPTLoader, TextLoader, UnstructuredMarkdownLoader
)
from rag_qa.edu_text_spliter import (
    ChineseRecursiveTextSplitter, MarkdownTextSplitter
)

# 定义支持的文件类型及其对应的加载器字典
document_loaders = {
    ".txt": TextLoader, # langchian
    ".md": UnstructuredMarkdownLoader,  # langchian
    ".pdf": OCRPDFLoader, # 自定义
    ".docx": OCRDOCLoader, # 自定义
    ".ppt": OCRPPTLoader, # 自定义
    ".pptx": OCRPPTLoader, # 自定义
    ".jpg": OCRIMGLoader, # 自定义
    ".jpeg": OCRIMGLoader, # 自定义
    ".png": OCRIMGLoader, # 自定义
}

# 定义函数，从指定文件夹加载多种类型文件并添加元数据
def load_documents_from_directory(directory_path):
    """
    加载指定目录下的所有支持的文件类型，并添加元数据。
    :param directory_path: 要处理的文档数据的目录
    :return: [Document]
    """
    # 初始化一个空列表来存储文档对象
    documents = []
    # 获取支持的文件扩展名集合
    supported_extensions = set(document_loaders.keys())

    # 遍历目录中的文件
    for root, _, files in os.walk(directory_path):
        # print(root, files)
        # 从目录名获取学科的名字类别
        # ../data/ai_data → ai_data → ai
        source = os.path.basename(root).replace("_data", "")
        # print(source)

        # 遍历所有文件
        for file in files:
            # 构造文件的完整路径
            file_path = os.path.join(root, file)
            # 扩展名转小写并获取
            # ../data/ai_data/xxx.md→[../data/ai_data/xxx, .md]→.md
            file_extension = os.path.splitext(file_path)[1].lower()
            # print(file_extension)
            # 判断文件扩展名是否在支持的扩展名集合中
            if file_extension in supported_extensions:
                try:
                    # 获取对应的加载器
                    loader_class = document_loaders[file_extension]
                    # 实例化加载器，并传入文件路径
                    if file_extension == ".txt":
                        loader = loader_class(file_path,
                                              encoding="utf-8")
                    else:
                        loader = loader_class(file_path)

                    # 加载文档，返回 [Document,...]
                    loaded_docs = loader.load()

                    # 遍历加载的每个文档
                    for doc in loaded_docs:
                        # 为文档添加元数据: 溯源（排查清理孤儿文档、文档更新）
                        doc.metadata['source'] = source # 学科标记
                        # 文件路径
                        doc.metadata['file_path'] = file_path
                        # 文档创建的时间戳，时间进行格式化
                        doc.metadata['timestamp'] = datetime.now().isoformat()
                        # doc.metadata['版本'] = 'v1'

                    # 将文档添加到结果列表中
                    documents.extend(loaded_docs)
                    logger.info(f"加载[Doc]数量：{len(loaded_docs)} ‘"
                                f"← from {file_path}")
                except Exception:
                    logger.exception(f"加载文件 {file_path} 失败")

            else:
                logger.warning(f"不支持的文件类型: {file_path}")

    return documents


# 定义函数，处理文档并进行分层切分，返回子块文档对象列表 [Document]
def process_documents(
        directory_path, # 文档目录路径
        parent_chunk_size=Config.PARENT_CHUNK_SIZE, # 父块大小
        child_chunk_size=Config.CHILD_CHUNK_SIZE, # 子块大小
        chunk_overlap=Config.CHUNK_OVERLAP # 块重叠
    ) -> [Document]:

    # 加载文档
    documents = load_documents_from_directory(directory_path)

    # 切割器
    parent_splitter = ChineseRecursiveTextSplitter(
        chunk_size=parent_chunk_size, # 父块大小
        chunk_overlap=chunk_overlap, # 块重叠
    )
    child_splitter = ChineseRecursiveTextSplitter(
        chunk_size=child_chunk_size, # 子块大小
        chunk_overlap=chunk_overlap, # 块重叠
    )
    # md专门的切割器
    markdown_parent_splitter = MarkdownTextSplitter(
        chunk_size=parent_chunk_size, # 父块大小
        chunk_overlap=chunk_overlap, # 块重叠
    )
    markdown_child_splitter = MarkdownTextSplitter(
        chunk_size=child_chunk_size, # 子块大小
        chunk_overlap=chunk_overlap, # 块重叠
    )

    # 存储子块的列表
    child_chunks = []

    for i, doc in enumerate(documents):
        # 获取文件的扩展名
        file_extension = os.path.splitext(
            doc.metadata['file_path'])[1].lower()

        # 判断是不是md文件
        is_markdown = (file_extension == '.md')
        # 再选择父块切割器
        if is_markdown:
            parent_splitter_to_use = markdown_parent_splitter
        else:
            parent_splitter_to_use = parent_splitter
        # 选择子块切割器
        if is_markdown:
            child_splitter_to_use = markdown_child_splitter
        else:
            child_splitter_to_use = child_splitter

        logger.info(f"处理文档: {doc.metadata['file_path']}, "
                    f"使用切分器: "
                    f"{'Markdown' if is_markdown else 'ChineseRecursive'}")

        # 切割父块 : [Document]
        parent_docs = parent_splitter_to_use.split_documents([doc])
        # logger.info(type(parent_docs))
        # exit()

        for j, parent_doc in enumerate(parent_docs):
            # logger.info(type(parent_doc))
            # exit()
            # 父块唯一id
            parent_id = f'doc_{i}_parent_{j}'
            # 为父块添加元数据
            parent_doc.metadata['parent_id'] = parent_id
            # todo 将父块的文本内容也添加到元数据中
            parent_doc.metadata["parent_content"] = parent_doc.page_content

            # 切割子块 : [Document]
            sub_chunks = child_splitter_to_use.split_documents(
                [parent_doc])
            # 遍历子块
            for k, sub_chunk in enumerate(sub_chunks):
                # 为子块添加元数据
                sub_chunk.metadata['parent_id'] = parent_id
                # todo 将父块的文本内容添加到子块的元数据中
                sub_chunk.metadata["parent_content"] = (
                    parent_doc.page_content)
                # 为子块生成唯一 ID，格式为 "parent_id_child_k"
                sub_chunk.metadata["id"] = \
                    f"{parent_id}_child_{k}"
                # 存储子块
                child_chunks.append(sub_chunk)

    logger.info(f'子块的数据量：{len(child_chunks)}')

    return child_chunks # 返回子块文档对象列表



if __name__ == '__main__':
    # data_dir = '../data/ai_data'
    # load_documents_from_directory(data_dir)

    chunks = process_documents(
        directory_path=Config.DATA_DIR,
        parent_chunk_size=Config.PARENT_CHUNK_SIZE,
        child_chunk_size=Config.CHILD_CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
    )
    # print(chunks)
    print(len(chunks))
    print(type(chunks[0]), chunks[0])
















