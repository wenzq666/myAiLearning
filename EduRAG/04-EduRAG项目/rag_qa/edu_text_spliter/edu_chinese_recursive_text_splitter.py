"""
EduRAG 中文递归文本分割器模块。

本模块实现了针对中文文本优化的 RecursiveCharacterTextSplitter，
支持多级分隔符（段落、换行、中文标点、英文标点等）递归拆分，
适用于 RAG 场景下中文教育文档的文本分块处理。
"""

import re
from typing import List, Optional, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _split_text_with_regex_from_end(
        text: str, separator: str, keep_separator: bool
) -> List[str]:
    """
    从文本末尾使用正则表达式分割文本。

    与默认的 re.split 不同，本函数在 keep_separator=True 时，
    将分隔符附加到其前面的文本片段（即分隔符归属于前一个 chunk 的末尾），
    这对于中文文本保持语义完整性非常重要。

    Args:
        text: 待分割的原始文本字符串。
        separator: 用于分割的正则表达式模式字符串（如 "。|！|？"）。
        keep_separator: 是否保留分隔符在结果中。
            - True: 分隔符被保留并附加到前一个片段末尾。
            - False: 分隔符被丢弃。

    Returns:
        分割后的非空文本片段列表。
    """
    # 根据是否提供了分隔符，采用不同的分割策略
    if separator:
        if keep_separator:
            # 使用捕获组 () 包裹分隔符，使 re.split 将分隔符也保留在结果中
            # 例如: re.split(f"({separator})", text) 会返回 [text1, sep1, text2, sep2, ...]
            _splits = re.split(f"({separator})", text)
            # print(f"Splits with separators: {_splits}")
            # 将分隔符"归并"到其前面的文本片段中（从末尾方向合并）
            # 例如: [text1, sep1, text2, sep2] -> [text1+sep1, text2+sep2]
            splits = ["".join(i) for i in zip(_splits[0::2], _splits[1::2])]
            # print(f"Splits after merging separators: {splits}")
            # 如果分割结果为奇数个元素，说明末尾有一段文本没有对应的分隔符，单独追加
            if len(_splits) % 2 == 1:
                splits += _splits[-1:]
        else:
            # 不保留分隔符，直接使用 re.split 丢弃分隔符
            splits = re.split(separator, text)
    else:
        # 无分隔符时，按单字符逐字拆分（作为最终兜底策略）
        splits = list(text)
    # 过滤掉空字符串
    return [s for s in splits if s != ""]


class ChineseRecursiveTextSplitter(RecursiveCharacterTextSplitter):
    """
    针对中文文本优化的递归字符文本分割器。

    继承自 langchain_text_splitters 的 RecursiveCharacterTextSplitter，
    在默认基础上增加了中文标点分隔符支持（。、！、？、；、，），
    并调整了分割顺序为"从末尾归并分隔符"，使分割后的 chunk 更符合中文阅读习惯。

    默认分隔符优先级（从高到低）：
        1. "\\n\\n"   —— 段落分隔（空行）
        2. "\\n"     —— 换行符
        3. "。|！|？" —— 中文句末标点
        4. "\\.\\s|\\!\\s|\\?\\s" —— 英文句末标点+空格
        5. "；|;\\s"  —— 分号
        6. "，|,\\s"  —— 逗号
    """

    def __init__(
            self,
            separators: Optional[List[str]] = None,
            keep_separator: bool = True,
            is_separator_regex: bool = True,
            **kwargs: Any,
    ) -> None:
        """
        初始化中文递归文本分割器。

        Args:
            separators: 自定义分隔符列表，按优先级从高到低排列。
                若为 None，则使用内置的默认中文分隔符列表。
            keep_separator: 是否在分割结果中保留分隔符。默认为 True，
                保留分隔符可使文本语义更完整。
            is_separator_regex: 分隔符是否作为正则表达式解析。
                默认为 True，因为默认分隔符中包含 "|" 等正则元字符。
            **kwargs: 传递给父类 RecursiveCharacterTextSplitter 的额外参数，
                常用参数包括：
                    - chunk_size (int): 每个文本块的最大长度（字符数）。
                    - chunk_overlap (int): 相邻文本块之间的重叠字符数。
                    - length_function (Callable): 用于计算文本长度的函数。
        """
        # 调用父类初始化，设置 keep_separator 及 chunk_size、chunk_overlap 等参数
        super().__init__(keep_separator=keep_separator, **kwargs)
        # 使用自定义分隔符或默认的中文多级分隔符列表
        self._separators = separators or [
            "\n\n",              # 第一级：段落分隔（双换行）
            "\n",               # 第二级：单换行
            "。|！|？",          # 第三级：中文句末标点
            "\.\s|\!\s|\?\s",   # 第四级：英文句末标点+空白
            "；|;\s",            # 第五级：分号
            "，|,\s"             # 第六级：逗号
        ]
        self._is_separator_regex = is_separator_regex

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """
        核心递归分割逻辑：按优先级选择分隔符对文本进行分割，
        对仍超过 chunk_size 的片段递归使用下一级分隔符继续分割。

        Args:
            text: 当前待分割的文本片段。
            separators: 当前可用的分隔符列表（按优先级从高到低）。

        Returns:
            最终分割好的文本块列表，每个块长度不超过 chunk_size。
        """
        final_chunks = []
        # --- 第一步：从分隔符列表中找到第一个在文本中存在的分隔符 ---
        separator = separators[-1]  # 默认使用最低优先级的分隔符
        # print(f"Trying separator: {separator}")
        new_separators = []         # 剩余可用的下一级分隔符
        for i, _s in enumerate(separators):
            # 如果分隔符需要作为正则使用，保持原样；否则转义特殊字符
            _separator = _s if self._is_separator_regex else re.escape(_s)
            # print(f"Trying separator: {_s}")
            if _s == "":
                # 空字符串表示按字符逐个分割（最终兜底）
                separator = _s
                break
            if re.search(_separator, text):
                # 找到第一个匹配的分隔符，记录它及其后续的低优先级分隔符
                separator = _s
                # print(f"Found separator: {_s}")
                new_separators = separators[i + 1:]
                # print(f"New separators: {new_separators}")
                break

        # --- 第二步：使用选定的分隔符对文本进行初步分割 ---
        _separator = separator if self._is_separator_regex else re.escape(separator)
        # print(f"Using separator1: {_separator}")
        splits = _split_text_with_regex_from_end(text, _separator, self._keep_separator)

        # --- 第三步：合并短片段，递归拆分长片段 ---
        _good_splits = []  # 收集长度小于 chunk_size 的片段，后续合并
        # 合并片段时的连接符：keep_separator 模式下用空字符串（分隔符已保留在片段中）
        _separator = "" if self._keep_separator else separator
        # print(f"Using separator2: {_separator}")
        for s in splits:
            if self._length_function(s) < self._chunk_size:
                # 片段长度未超标，加入待合并列表
                _good_splits.append(s)
            else:
                # 片段长度超标，先合并之前收集的好片段
                if _good_splits:
                    merged_text = self._merge_splits(_good_splits, _separator)
                    final_chunks.extend(merged_text)
                    _good_splits = []
                if not new_separators:
                    # 没有更低优先级的分隔符了，直接保留（可能超出 chunk_size）
                    final_chunks.append(s)
                else:
                    # 递归：对超长片段使用下一级分隔符继续分割
                    other_info = self._split_text(s, new_separators)
                    final_chunks.extend(other_info)
        # 处理循环结束后剩余的短片段
        if _good_splits:
            merged_text = self._merge_splits(_good_splits, _separator)
            final_chunks.extend(merged_text)
        # --- 第四步：后处理 —— 去除首尾空白、合并多余换行、过滤空块 ---
        return [re.sub(r"\n{2,}", "\n", chunk.strip()) for chunk in final_chunks if chunk.strip() != ""]


# ==================== 测试入口 ====================
if __name__ == "__main__":
    # 创建一个中文递归文本分割器实例，chunk_size=150，重叠=30
    text_splitter = ChineseRecursiveTextSplitter(
        keep_separator=True,       # 保留标点分隔符
        is_separator_regex=True,   # 分隔符按正则解析
        chunk_size=150,            # 每个文本块最大 150 个字符
        chunk_overlap=30           # 相邻块之间重叠 30 个字符
    )
    # 测试用中文文本（对外贸易形势报告片段）
    ls = [
        """中国对外贸易形势报告（75页）。前 10 个月，一般贸易进出口 19.5 万亿元，增长 25.1%， 比整体进出口增速高出 2.9 个百分点，占进出口总额的 61.7%，较去年同期提升 1.6 个百分点。其中，一般贸易出口 10.6 万亿元，增长 25.3%，占出口总额的 60.9%，提升 1.5 个百分点；进口8.9万亿元，增长24.9%，占进口总额的62.7%， 提升 1.8 个百分点。加工贸易进出口 6.8 万亿元，增长 11.8%， 占进出口总额的 21.5%，减少 2.0 个百分点。其中，出口增 长 10.4%，占出口总额的 24.3%，减少 2.6 个百分点；进口增 长 14.2%，占进口总额的 18.0%，减少 1.2 个百分点。此外， 以保税物流方式进出口 3.96 万亿元，增长 27.9%。其中，出 口 1.47 万亿元，增长 38.9%；进口 2.49 万亿元，增长 22.2%。前三季度，中国服务贸易继续保持快速增长态势。服务 进出口总额 37834.3 亿元，增长 11.6%；其中服务出口 17820.9 亿元，增长 27.3%；进口 20013.4 亿元，增长 0.5%，进口增 速实现了疫情以来的首次转正。服务出口增幅大于进口 26.8 个百分点，带动服务贸易逆差下降 62.9%至 2192.5 亿元。服 务贸易结构持续优化，知识密集型服务进出口 16917.7 亿元， 增长 13.3%，占服务进出口总额的比重达到 44.7%，提升 0.7 个百分点。 二、中国对外贸易发展环境分析和展望 全球疫情起伏反复，经济复苏分化加剧，大宗商品价格 上涨、能源紧缺、运力紧张及发达经济体政策调整外溢等风 险交织叠加。同时也要看到，我国经济长期向好的趋势没有 改变，外贸企业韧性和活力不断增强，新业态新模式加快发 展，创新转型步伐提速。产业链供应链面临挑战。美欧等加快出台制造业回迁计 划，加速产业链供应链本土布局，跨国公司调整产业链供应 链，全球双链面临新一轮重构，区域化、近岸化、本土化、 短链化趋势凸显。疫苗供应不足，制造业"缺芯"、物流受限、 运价高企，全球产业链供应链面临压力。 全球通胀持续高位运行。能源价格上涨加大主要经济体 的通胀压力，增加全球经济复苏的不确定性。世界银行今年 10 月发布《大宗商品市场展望》指出，能源价格在 2021 年 大涨逾 80%，并且仍将在 2022 年小幅上涨。IMF 指出，全 球通胀上行风险加剧，通胀前景存在巨大不确定性。""",
        ]
    # 逐条文本进行分割并打印结果
    for inum, text in enumerate(ls):
        print(inum)
        chunks = text_splitter.split_text(text)
        print(f"Total chunks: {len(chunks)}")
        for chunk in chunks:
            print('chunk--->', chunk)
