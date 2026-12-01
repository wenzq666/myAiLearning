import asyncio

import fitz
from langchain_core.messages import SystemMessage, HumanMessage

from backend.agents.resume.prompts import EXTRACT_STRUCTURED_PROMPT, SYSTEM_PROMPT
from backend.agents.resume.state import ResumeState, ResumeStructured
from backend.core.llm_factory import get_structured_llm
from backend.core.logger import get_logger

logger = get_logger(__name__)

def _sync_extract_text(pdf_path: str) -> dict:
                          # PyMuPDF
    doc = fitz.open(pdf_path)
    print(doc)
    page_count = len(doc)
    print(page_count)
    all_text_parts = []

    for page in doc:
        # get_text("blocks") 返回每个文本块：(x0, y0, x1, y1, text, block_no, block_type)
        blocks = page.get_text("blocks")
        text_blocks = [b for b in blocks if b[6] == 0]   # block_type==0 表示文字块（排除图片块）
        if not text_blocks:
            continue

        # 判断是否双栏：看文本块的横坐标 x0 分布在左半还是右半
        page_width = page.rect.width
        midpoint   = page_width / 2
        left_blocks  = [b for b in text_blocks if b[0] < midpoint - 20]   # 偏左
        right_blocks = [b for b in text_blocks if b[0] >= midpoint - 20]  # 偏右
        # 左右都有足够多的块，且右侧占比超过 30% → 判定为双栏
        is_two_column = (
            len(left_blocks) >= 2 and len(right_blocks) >= 2
            and len(right_blocks) / max(len(text_blocks), 1) > 0.3
        )

        if is_two_column:
            # 双栏：左栏按 y（从上到下）排好读完，再读右栏
            left_sorted  = sorted(left_blocks,  key=lambda b: b[1])
            right_sorted = sorted(right_blocks, key=lambda b: b[1])
            page_text = (
                "\n".join(b[4].strip() for b in left_sorted  if b[4].strip())
                + "\n"
                + "\n".join(b[4].strip() for b in right_sorted if b[4].strip())
            )
        else:
            # 单栏：直接按 y 从上到下读
            sorted_blocks = sorted(text_blocks, key=lambda b: b[1])
            page_text = "\n".join(b[4].strip() for b in sorted_blocks if b[4].strip())

        all_text_parts.append(page_text)

    doc.close()
    raw_text = "\n\n---PAGE BREAK---\n\n".join(all_text_parts)   # 多页之间插入分页标记
    return {"raw_text": raw_text, "page_count": page_count}


async def extract_text_node(state: ResumeState) -> dict:
    pdf_path = state["pdf_local_path"]
    try:
        loop = asyncio.get_running_loop()
        # 把同步的 PDF 解析丢到线程池执行，不阻塞事件循环
        result = await loop.run_in_executor(None, _sync_extract_text, pdf_path)
        raw_text, page_count = result["raw_text"], result["page_count"]

        # 兜底：提取文字过少（<200字），多半是扫描件/图片 PDF，记警告（不引入 OCR 重依赖）
        if len(raw_text.strip()) < 200:
            logger.warning("extract_text.text_too_short", text_length=len(raw_text.strip()))

        logger.info("extract_text.done", page_count=page_count, text_length=len(raw_text))
        return {"raw_text": raw_text, "page_count": page_count}
    except Exception as e:
        logger.error("extract_text.failed", error=str(e))
        raise


async def extract_structured_node(state: ResumeState) -> dict:
    raw_text = state["raw_text"]
    # 超长截断：简历一般 1-2 页，截前 4000 字防止超出 context 且省 token
    text_for_llm = raw_text[:4000] if len(raw_text) > 4000 else raw_text
    prompt = EXTRACT_STRUCTURED_PROMPT.format(resume_text=text_for_llm)

    # 关键：拿一个「绑定了 ResumeStructured 结构」的模型（回顾 3.4 / 2.3）
    structured_llm = get_structured_llm("resume", ResumeStructured)

    structured_dict = None
    for attempt in range(2):                          # 最多尝试 2 次
        try:
            # ainvoke 后直接返回一个 ResumeStructured 对象（不是文本！）
            result = await structured_llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])
            if result is None:                        # ★ 结构化输出可能返回 None（见下方提示）
                raise ValueError("structured output returned None")
            structured_dict = result.model_dump()     # 转成普通字典，存进 State
            break                                     # 成功 → 跳出重试
        except Exception as e:
            if attempt == 0:
                logger.warning("extract_structured.retry", error=str(e))
                await asyncio.sleep(1)                 # 等 1 秒重试
            else:
                logger.warning("extract_structured.failed", error=str(e))

    if structured_dict is None:                       # 两次都失败 → 降级为空结构
        structured_dict = ResumeStructured(name="未能提取").model_dump()

    logger.info("extract_structured.done",
                name=structured_dict.get("name", ""),
                projects_count=len(structured_dict.get("projects", [])))
    return {"structured": structured_dict}



if __name__ == '__main__':
    print()
    path = "./data/sample_resume_anonymized.pdf"
    # print(_sync_extract_text(path))

    async def main():
        state = {"pdf_local_path":path}
        result = await extract_text_node(state)
        print(f"result-->{result}")

        print('***********************************************')

        state.update(result)
        result2 = await extract_structured_node(state)
        print(result2)

    asyncio.run(main())