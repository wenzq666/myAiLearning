"""
异步多路检索模块 (vector_store_async.py)

在原有 VectorStore 同步混合检索的基础上，实现 Multi-Query Retrieval 架构：

  ┌──────────────────────────────────────────────────────────────────────┐
  │                        异步多路检索完整流水线                          │
  │                                                                      │
  │  用户 query ──┬── 路1: 原始 query ──► BGE-M3(稠密+稀疏) ──► Milvus ─┐ │
  │               │                                                     │ │
  │               └── 路2: LLM 改写 query ─► BGE-M3(稠密+稀疏) ─► Milvus ┤ │
  │                   (ainvoke, 超时2s降级)         ▲                    │ │
  │                                                 │                    │ │
  │          两路 asyncio.gather 并发执行 ──────────┘                    │ │
  │                                      ▼                              │
  │                          RRF 融合 (k=60, 按 doc_id)                  │
  │                                      ▼                              │
  │                     parent_id 父块去重 (复用基类)                     │
  │                                      ▼                              │
  │            BGE-Reranker 精排 (用【原始 query】, 取 Top-M)            │
  └──────────────────────────────────────────────────────────────────────┘

设计要点（面试必答）：
  1. 改写是"增益"不是"替代"：原始 query 保底一路，改写 query 提升召回
  2. 每一路内部仍是 BGE-M3 稠密+稀疏混合检索（WeightedRanker 融合），
     两路 query 之间再用 RRF 融合 → 两级融合架构
  3. pymilvus / BGEM3EmbeddingFunction / CrossEncoder 均为同步阻塞库，
     用 asyncio.to_thread 丢到线程池，避免阻塞事件循环
  4. 改写用 LLM 原生 ainvoke 异步接口 + asyncio.wait_for 超时降级
  5. Reranker 精排必须用原始 query：改写只用于召回，精排需对齐用户真实意图
"""

import asyncio
import time

from pymilvus import AnnSearchRequest, WeightedRanker
from langchain_core.documents import Document

from base import Config, logger
from rag_qa.core.vector_store import VectorStore
from rag_qa.core.llm_provider import get_llm


# query 改写提示词：约束模型只输出改写结果，不输出解释
REWRITE_PROMPT = """你是检索查询改写助手。请将用户问题改写为更适合向量检索的形式，要求：
1. 保持原意不变，补全省略的上下文信息
2. 适当补充同义/近义表述，提升召回率
3. 只输出改写后的问题本身，不要输出任何解释

用户问题：{query}
改写后的问题："""


class AsyncVectorStore(VectorStore):
    """
    异步多路检索向量存储。

    继承 VectorStore，完整复用：
      - self.client           Milvus 客户端
      - self.embedding_function  BGE-M3 嵌入模型（稠密+稀疏）
      - self.reranker         BGE-Reranker 交叉编码器
      - _get_unique_parent_docs  父块去重静态方法

    新增能力：
      - LLM query 改写（超时降级）
      - asyncio 多路并发检索
      - RRF 排名融合
      - 异步 Reranker 精排
    """

    async def _rewrite_query(self, query, timeout=60):
        """
        使用 LLM 异步改写 query。

        降级策略（面试重点）：
          - LLM 调用是网络 IO，可能超时/失败
          - 用 asyncio.wait_for 设置 60s 超时
          - 任何异常（超时、API错误、限流）→ 返回 None，主流程降级为单路检索
          - 保证改写失败不影响核心检索链路可用性

        :param query: 原始用户查询
        :param timeout: 改写超时时间（秒），默认 60s
        :return: 改写后的 query 字符串；失败返回 None
        """
        try:
            llm = get_llm()  # 单例 ChatTongyi，LangChain ChatModel 原生支持 ainvoke
            prompt = REWRITE_PROMPT.format(query=query)
            # wait_for 包裹异步调用：超时抛出 asyncio.TimeoutError
            response = await asyncio.wait_for(
                llm.ainvoke(prompt),
                timeout=timeout
            )
            rewritten = response.content.strip()
            logger.info(f'query 改写: "{query}" -> "{rewritten}"')
            return rewritten
        except Exception as e:
            # 超时/网络错误/API异常 统一降级：只用原始 query 单路检索
            logger.warning(f'query 改写失败，降级为单路检索: {e}')
            return None

    def _hybrid_search_once(self, embeddings, query_idx, k, source_filter):
        """
        单路混合检索（同步方法，将被 asyncio.to_thread 包装后并发调用）。

        每一路内部流程与原 hybrid_search_with_rerank 的步骤1~5完全一致：
          稠密向量检索 + 稀疏向量检索 → WeightedRanker(1.0, 0.7) 融合

        :param embeddings: 批量向量化结果 {'dense': [...], 'sparse': [...]}
        :param query_idx: 当前路对应的 query 在批量结果中的索引
        :param k: 该路返回的 Top-K 子块数量
        :param source_filter: 学科过滤条件
        :return: [(doc_id, Document), ...] 按融合排名排序的命中列表
                 （保留 doc_id 供后续 RRF 融合按 id 对齐）
        """
        # ===== 提取该路 query 的稠密向量 =====
        dense_query_vector = embeddings['dense'][query_idx]

        # ===== 提取该路 query 的稀疏向量（CSR → {token_id: weight} 字典）=====
        sparse_query_vector = {}
        row = embeddings['sparse'][query_idx].tocsr()
        for idx, value in zip(row.indices, row.data):
            sparse_query_vector[idx] = value

        # ===== 构建学科过滤表达式 =====
        filter_expr = f"source == '{source_filter}'" if source_filter else ""

        # ===== 构建稠密向量检索请求（语义路）=====
        dense_request = AnnSearchRequest(
            data=[dense_query_vector],
            anns_field='dense_vector',
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=k,
            expr=filter_expr,
        )

        # ===== 构建稀疏向量检索请求（关键词路）=====
        sparse_request = AnnSearchRequest(
            data=[sparse_query_vector],
            anns_field='sparse_vector',
            param={"metric_type": "IP", "params": {}},
            limit=k,
            expr=filter_expr,
        )

        # ===== 执行该路的稠密+稀疏混合检索 =====
        # WeightedRanker(1.0, 0.7)：语义:关键词 = 1.0:0.7，与原版保持一致
        # （如需，也可替换为 RRFRanker(k=60) 做排名融合）
        results = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_request, sparse_request],
            ranker=WeightedRanker(1.0, 0.7),
            limit=k,
            output_fields=["text", 'parent_id', 'parent_content', 'source', 'timestamp']
        )

        # ===== 转换结果，保留 doc_id（RRF 融合的对齐键）=====
        # hybrid_search 融合后只有一路结果：results[0]
        # 每个命中 ret 包含: 'id'(主键MD5), 'distance'(分数), 'entity'(标量字段)
        ranked_hits = []
        for ret in results[0]:
            hit_entity = ret['entity']
            doc = Document(
                page_content=hit_entity['text'],
                metadata={
                    "parent_id": hit_entity['parent_id'],
                    "parent_content": hit_entity['parent_content'],
                    "source": hit_entity['source'],
                    "timestamp": hit_entity['timestamp']
                }
            )
            ranked_hits.append((ret['id'], doc))  # (主键ID, 文档) 元组
        return ranked_hits

    @staticmethod
    def _rrf_fusion(result_lists, rrf_k=60):
        """
        RRF（Reciprocal Rank Fusion，倒数排名融合）算法实现。

        核心思想（面试必答）：
          - 不使用各路的原始分数（不同路分数量纲不同，不可直接相加）
          - 只使用【排名位置】：文档 d 的融合分数 = Σ 1/(rrf_k + rank_i(d))
          - rank_i(d)：文档 d 在第 i 路结果中的排名（从 0 开始）
          - rrf_k=60：平滑常数，防止头部文档分数过度集中
            （k 越小 → 头部权重越大；k=60 是业界经验值，来自原论文）

        举例：文档 A 在路1排名第0、路2排名第3
              score(A) = 1/(60+0+1) + 1/(60+3+1) = 0.01639 + 0.01563 = 0.03202

        :param result_lists: [[(doc_id, Document), ...], ...] 多路检索结果，
                             每路内部按相关性降序排列
        :param rrf_k: RRF 平滑常数，默认 60
        :return: [Document] 按 RRF 分数降序排列的融合结果（已按 doc_id 去重）
        """
        rrf_scores = {}  # doc_id -> 累计 RRF 分数
        doc_map = {}     # doc_id -> Document 对象（保留首次出现的引用）

        for docs in result_lists:
            for rank, (doc_id, doc) in enumerate(docs):
                # 累加该文档在各路中的倒数排名分
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) \
                    + 1.0 / (rrf_k + rank + 1)
                # setdefault：同一文档在多路命中时，只保留第一份引用
                doc_map.setdefault(doc_id, doc)

        # 按 RRF 分数降序排序 doc_id，再映射回 Document
        sorted_ids = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)
        return [doc_map[doc_id] for doc_id in sorted_ids]

    async def hybrid_search_async(
            self,
            query,
            k=Config.RETRIEVAL_K,
            source_filter=None
    ):
        """
        异步多路混合检索主入口：改写 → 并发检索 → RRF融合 → 父块去重 → 精排。

        :param query: 用户原始查询
        :param k: 每路检索的 Top-K 子块数量
        :param source_filter: 学科过滤条件
        :return: 精排后的 Top-M 父文档列表 [Document]（M = Config.CANDIDATE_M）
        """
        start_time = time.time()

        # ===== 步骤1：LLM 异步改写 query（带超时降级）=====
        # 改写是增益不是替代：原始 query 永远保底一路
        rewritten = await self._rewrite_query(query)

        # 组装查询列表：路1 = 原始 query（必有）；路2 = 改写 query（可选）
        queries = [query]
        if rewritten and rewritten != query.strip():
            queries.append(rewritten)
        logger.info(f'本次检索共 {len(queries)} 路: {queries}')

        # ===== 步骤2：批量向量化（一次 BGE-M3 调用处理所有 query）=====
        # 优化点：多个 query 合并成一次批量推理，比逐路单独调用 GPU 利用率更高
        # asyncio.to_thread：embedding 是同步 GPU/CPU 密集操作，丢线程池执行
        embeddings = await asyncio.to_thread(self.embedding_function, queries)

        # ===== 步骤3：asyncio.gather 并发执行多路检索 =====
        # 每路 = 一次同步 hybrid_search（稠密+稀疏），用 to_thread 包装
        # 并发收益：总耗时 ≈ max(各路耗时) 而非 sum(各路耗时)
        #   串行：路1(150ms) + 路2(150ms) = 300ms
        #   并发：max(150ms, 150ms) ≈ 150ms
        tasks = [
            asyncio.to_thread(
                self._hybrid_search_once, embeddings, i, k, source_filter
            )
            for i in range(len(queries))
        ]
        # return_exceptions=True：某一路失败（异常）不影响其他路，
        # 异常会作为结果返回而不是抛出，后续过滤即可 → 单路故障降级
        result_lists = await asyncio.gather(*tasks, return_exceptions=True)

        # 过滤掉失败的路（异常对象）和空结果
        valid_lists = [
            r for r in result_lists
            if not isinstance(r, Exception) and r
        ]
        if not valid_lists:
            logger.error('所有检索路均失败或为空')
            return []

        # ===== 步骤4：RRF 融合多路结果（按 doc_id 对齐去重）=====
        fused_docs = AsyncVectorStore._rrf_fusion(valid_lists, rrf_k=60)
        # 截断控制进入后续环节的子块规模（多路召回最多 ~2k 个子块）
        fused_docs = fused_docs[:k * 2]
        logger.info(f'RRF 融合后子块数: {len(fused_docs)}')

        # ===== 步骤5：子块 → 父文档 聚合去重（复用基类静态方法）=====
        # 基类方法签名为 list[list[Document]]，将融合结果包装成单路传入
        parent_docs = VectorStore._get_unique_parent_docs([fused_docs])

        # 父文档数量不足 Top-M 时，无需精排直接返回
        if len(parent_docs) <= Config.CANDIDATE_M:
            return parent_docs

        # ===== 步骤6：BGE-Reranker 精排 =====
        # 关键设计：精排必须使用【原始 query】而非改写 query
        #   改写 query 只用于扩大召回（粗排阶段），
        #   精排要对齐用户真实意图，避免改写偏差影响最终排序
        pairs = [[query, doc.page_content] for doc in parent_docs]
        # reranker.predict 是同步 GPU 推理，to_thread 包装避免阻塞事件循环
        scores = await asyncio.to_thread(self.reranker.predict, pairs)

        ranked_parent_docs = [
            doc for _, doc in
            sorted(zip(scores, parent_docs), key=lambda x: x[0], reverse=True)
        ]

        elapsed = time.time() - start_time
        logger.info(f'异步多路检索完成，总耗时: {elapsed:.3f}s')
        return ranked_parent_docs[:Config.CANDIDATE_M]


if __name__ == '__main__':
    """
    测试入口：对比 异步多路检索 vs 原同步单路检索 的效果与耗时。
    """
    async def main():
        store = AsyncVectorStore()
        query = '模型评估指标'

        # --- 异步多路检索（改写 + 双路并发 + RRF + 精排）---
        print('=' * 20, '异步多路检索', '=' * 20)
        t1 = time.time()
        docs = await store.hybrid_search_async(query)
        print(f'耗时: {time.time() - t1:.3f}s, 返回父文档数: {len(docs)}')
        for doc in docs:
            print('-' * 20)
            print(doc.page_content[:50])

        # --- 原同步单路检索（对比组）---
        print('=' * 20, '原同步单路检索', '=' * 20)
        t2 = time.time()
        docs2 = store.hybrid_search_with_rerank(query)
        print(f'耗时: {time.time() - t2:.3f}s, 返回父文档数: {len(docs2)}')

    asyncio.run(main())
