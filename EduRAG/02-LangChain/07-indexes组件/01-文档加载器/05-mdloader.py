
# from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_unstructured import UnstructuredLoader


""" todo 第一次运行需要先执行下边注释的2行代码
# unstructured包 依赖 NLTK包
# NLTK包 依赖名为averaged_perceptron_tagger_eng的语言模型包
# averaged_perceptron_tagger_eng 是 NLTK 里的英文词性标注模型文件包
# 虽然我们处理的是中文，但还是需要它
"""
# import nltk
# nltk.download('averaged_perceptron_tagger_eng')

"""因为目标文件是md格式
所以需要安装python的markdown三方包
不然报错！
ModuleNotFoundError: No module named 'markdown'
环境准备章节已经安装过了！
"""
# 你的 Markdown 文件路径
file_path = "./1.md"

# mode="elements" 会尝试把文档拆分成标题、正文、列表等独立元素, 得到几十上百个小 Document 对象, 结构化极强。
# mode="single" (默认) 会把所有文本合并成一个大的 Document
loader_unstructured = UnstructuredLoader(file_path, mode="elements")
docs_u = loader_unstructured.load()
print(docs_u)