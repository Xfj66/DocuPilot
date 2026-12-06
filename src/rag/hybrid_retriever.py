import hashlib
import re
import uuid
from typing import Any, Sequence

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from src.core.config import Settings, get_settings
from src.rag.embeddings import DocuPilotEmbedder, tokenize_mixed
from src.rag.seed_data import SEED_DOCUMENTS

# 业务口语/缩写 -> 标准政策术语扩展词典（用于离线确定性 Multi-Query 改写与同义增强）
DOMAIN_SYNONYM_MAP: dict[str, list[str]] = {
    "国奖": ["国家奖学金", "评选细则", "GPA", "SCI论文"],
    "学业奖": ["学业奖学金", "一等学业奖学金", "二等学业奖学金", "评定标准"],
    "发文章": ["发表论文", "学术成果", "SCI", "中文核心"],
    "挂科": ["不及格", "重修", "缓考"],
    "学硕": ["学术学位", "培养方案", "总学分"],
    "专硕": ["专业学位", "培养方案", "企业专业实践", "实践时长"],
    "出差报销": ["差旅费报销", "电子客票", "增值税发票", "住宿标准"],
    "寄样本": ["冷链样品运输", "生物试剂", "报销规范"],
    "异地看病": ["异地就医", "基本医保", "线上备案", "报销比例"],
    "商保": ["商业补充医疗保险", "理赔", "自付部分", "意外伤害"],
    "开证明": ["在读证明", "学籍", "中英文成绩单", "自助打印"],
    "修空调": ["宿舍", "空调不制冷", "后勤报修", "P1加急"],
    "订会议室": ["研讨室", "研修间", "预约规则", "扫码签到"],
    "刷卡": ["校园卡", "门禁权限", "重复扣款", "实体卡", "虚拟电子卡"],
    "进不去": ["502", "无法登录", "教务选课系统", "WebVPN"],
    "多扣钱": ["重复扣费", "多扣费", "异常消费", "退款核查"],
    "断网": ["有线网络断网", "端口故障", "交换机", "P0紧急故障"],
    "借书": ["图书馆", "借阅规则", "续借", "滞纳金"],
    "盲审": ["学位论文盲审", "查重", "复制比", "答辩"],
    "请假": ["离校外出请假", "导师审批", "销假"],
}


class KnowledgeDocument(BaseModel):
    doc_id: str
    title: str
    category: str
    year: str = "2026"
    content: str
    content_hash: str = ""

    def compute_hash(self) -> str:
        normalized = re.sub(r"\s+", "", f"{self.title}{self.content}").lower()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


class RetrievedChunk(BaseModel):
    doc_id: str
    title: str
    category: str
    year: str
    content: str
    content_hash: str
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    matched_subqueries: list[str] = Field(default_factory=list)


class MultiQueryRewriter:
    """将口语化或复合查询改写为多角度标准子查询，提升模糊与多跳召回。"""

    def __init__(self, settings: Settings | None = None, llm_client: Any | None = None) -> None:
        self.settings = settings or get_settings()
        self._llm_client = llm_client

    def _rule_expand(self, query: str) -> list[str]:
        sub_queries: list[str] = [query.strip()]

        # 1. 口语缩写 -> 标准术语改写子查询
        expanded_terms: list[str] = []
        for slang, formal_list in DOMAIN_SYNONYM_MAP.items():
            if slang in query:
                expanded_terms.extend(formal_list)
        if expanded_terms:
            dedup_terms = list(dict.fromkeys(expanded_terms))
            sub_queries.append(f"{query.strip()} {' '.join(dedup_terms[:6])}")

        # 2. 跨年份/对比类复合查询自动拆分（如“2025和2026培养方案区别”）
        years = list(dict.fromkeys(re.findall(r"202\d", query)))
        if len(years) >= 2:
            cleaned_topic = re.sub(r"202\d[版年]?", "", query)
            cleaned_topic = re.sub(r"(对比|比较|区别|差异|和|与|一下|有什么)", " ", cleaned_topic).strip()
            for y in years[:2]:
                sub_queries.append(f"{y}版 {cleaned_topic}".strip())

        # 3. 常见双对象对比拆分（如“一等和二等”、“校内医保和商保”）
        if any(sep in query for sep in ("对比", "区别", "差异", "不同点")):
            for pair_a, pair_b, topic in [
                ("一等", "二等", "学业奖学金 评定标准"),
                ("医保", "商保", "医疗保险 报销理赔"),
                ("医保", "商业", "医疗保险 报销理赔"),
                ("研讨室", "研修间", "预约规则 借用"),
                ("普通快递", "冷链", "报销 发票 验收单"),
            ]:
                if pair_a in query and pair_b in query:
                    sub_queries.append(f"{pair_a} {topic}")
                    sub_queries.append(f"{pair_b} {topic}")

        return list(dict.fromkeys(sub_queries))[:4]

    def rewrite(self, query: str, *, use_llm: bool = False) -> list[str]:
        rule_queries = self._rule_expand(query)
        if not use_llm or not self.settings.llm_api_key:
            return rule_queries

        try:
            from langchain_openai import ChatOpenAI

            llm = self._llm_client or ChatOpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                model=self.settings.llm_model,
                temperature=0.0,
                timeout=self.settings.llm_timeout_sec,
            )
            resp = llm.invoke(
                [
                    SystemMessage(
                        content="请将用户问题改写为2-3个更规范、不同检索角度的中文子查询，每行输出一条，不要编号。"
                    ),
                    HumanMessage(content=query),
                ]
            )
            lines = [ln.strip("- •0123456789. ") for ln in str(resp.content).splitlines() if ln.strip()]
            merged = list(dict.fromkeys([query.strip(), *lines[:2], *rule_queries]))
            return merged[:4]
        except Exception:
            return rule_queries


class HybridRAGEngine:
    """
    混合 RAG 检索引擎：
    - 索引层：Qdrant 稠密向量索引（优先连接 Docker Qdrant，不可达时自动降级 :memory:）+ BM25 稀疏索引；
    - 检索层：Multi-Query 多路并行召回 -> 内容哈希去重 -> RRF 倒数排名融合；
    - 重排层：综合语义、BM25、多查询共识与年份/实体精确匹配特征重排。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: DocuPilotEmbedder | None = None,
        qdrant_client: QdrantClient | None = None,
        prefer_memory_qdrant: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or DocuPilotEmbedder(self.settings)
        self.rewriter = MultiQueryRewriter(self.settings)
        self.collection_name = self.settings.qdrant_collection

        self.qdrant, self.qdrant_mode = self._init_qdrant(
            qdrant_client=qdrant_client,
            prefer_memory=prefer_memory_qdrant,
        )
        self._docs: list[KnowledgeDocument] = []
        self._doc_by_hash: dict[str, KnowledgeDocument] = {}
        self._bm25: BM25Okapi | None = None

    def _init_qdrant(
        self,
        *,
        qdrant_client: QdrantClient | None,
        prefer_memory: bool,
    ) -> tuple[QdrantClient, str]:
        if qdrant_client is not None:
            return qdrant_client, "custom"
        if not prefer_memory:
            try:
                remote = QdrantClient(url=self.settings.qdrant_url, timeout=2.0)
                remote.get_collections()
                return remote, "server"
            except Exception:
                pass
        return QdrantClient(":memory:"), "memory"

    def _ensure_collection(self) -> None:
        if self.qdrant.collection_exists(self.collection_name):
            self.qdrant.delete_collection(self.collection_name)
        self.qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE),
        )

    def ingest_documents(self, raw_docs: Sequence[dict[str, Any] | KnowledgeDocument]) -> int:
        """批量写入文档至 Qdrant 与 BM25 索引，写入阶段即执行内容哈希去重。"""
        unique_docs: list[KnowledgeDocument] = []
        seen_hashes: set[str] = set()

        for item in raw_docs:
            doc = item if isinstance(item, KnowledgeDocument) else KnowledgeDocument(**item)
            doc.content_hash = doc.compute_hash()
            if doc.content_hash in seen_hashes:
                continue
            seen_hashes.add(doc.content_hash)
            unique_docs.append(doc)

        self._docs = unique_docs
        self._doc_by_hash = {d.content_hash: d for d in unique_docs}

        # 1. 构建 BM25 稀疏索引
        tokenized_corpus = [tokenize_mixed(f"{d.title} {d.content}") for d in unique_docs]
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

        # 2. 构建 Qdrant 稠密向量索引
        texts = [f"{d.title}\n{d.content}" for d in unique_docs]
        vectors = self.embedder.embed_documents(texts)
        self._ensure_collection()

        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"docupilot:{doc.doc_id}")),
                vector=vec,
                payload=doc.model_dump(),
            )
            for doc, vec in zip(unique_docs, vectors)
        ]
        if points:
            self.qdrant.upsert(collection_name=self.collection_name, points=points)
        return len(unique_docs)

    def load_seed_knowledge_base(self) -> int:
        return self.ingest_documents(SEED_DOCUMENTS)

    def _dense_search_single(
        self,
        query: str,
        top_k: int,
        category: str | None = None,
    ) -> list[tuple[KnowledgeDocument, float]]:
        q_vec = self.embedder.embed_query(query)
        q_filter = None
        if category:
            q_filter = Filter(
                must=[FieldCondition(key="category", match=MatchValue(value=category))]
            )
        response = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=q_vec,
            query_filter=q_filter,
            limit=top_k,
        )
        hits: list[tuple[KnowledgeDocument, float]] = []
        for pt in response.points:
            payload = pt.payload or {}
            doc = KnowledgeDocument(**payload)
            hits.append((doc, float(pt.score)))
        return hits

    def _bm25_search_single(
        self,
        query: str,
        top_k: int,
        category: str | None = None,
    ) -> list[tuple[KnowledgeDocument, float]]:
        if not self._bm25 or not self._docs:
            return []
        q_tokens = tokenize_mixed(query)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)
        scored: list[tuple[KnowledgeDocument, float]] = []
        for doc, sc in zip(self._docs, scores):
            if category and doc.category != category:
                continue
            if sc > 0:
                scored.append((doc, float(sc)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def _rerank_candidates(
        self,
        original_query: str,
        sub_queries: list[str],
        candidates: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """
        多特征精细重排：
        融合 RRF 基础分、扩展查询词项覆盖率、标题命中度、年份精确匹配度与多子查询共识度。
        """
        combined_query_text = " ".join(sub_queries)
        q_tokens = set(tokenize_mixed(combined_query_text))
        q_bigrams = {t for t in q_tokens if len(t) >= 2}
        q_years = set(re.findall(r"202\d", original_query))

        max_rrf = max((c.rrf_score for c in candidates), default=1.0) or 1.0
        max_bm25 = max((c.bm25_score for c in candidates), default=1.0) or 1.0

        for cand in candidates:
            title_tokens = set(tokenize_mixed(cand.title))
            body_tokens = set(tokenize_mixed(cand.content))
            doc_tokens = title_tokens | body_tokens

            # 1. 关键词/双字词组覆盖率（更贴近 Cross-Encoder 的细粒度语义对齐）
            bigram_cov = (
                len(q_bigrams & doc_tokens) / max(1, len(q_bigrams)) if q_bigrams else 0.0
            )
            title_cov = (
                len(q_bigrams & title_tokens) / max(1, len(q_bigrams)) if q_bigrams else 0.0
            )

            # 2. 年份精确约束加分/惩罚（如问2025版方案时压制2026版干扰）
            year_bonus = 0.0
            if q_years:
                if cand.year in q_years or any(y in cand.title for y in q_years):
                    year_bonus = 0.18
                else:
                    year_bonus = -0.10

            # 3. 多子查询共识命中率
            consensus = len(cand.matched_subqueries) / max(1, len(sub_queries))

            norm_rrf = cand.rrf_score / max_rrf
            norm_bm25 = cand.bm25_score / max_bm25

            cand.rerank_score = round(
                0.35 * norm_rrf
                + 0.25 * bigram_cov
                + 0.20 * title_cov
                + 0.12 * norm_bm25
                + 0.08 * consensus
                + year_bonus,
                4,
            )

        candidates.sort(key=lambda x: x.rerank_score, reverse=True)
        return candidates

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        category: str | None = None,
        enable_multi_query: bool = True,
        enable_bm25: bool = True,
        enable_rerank: bool = True,
        rrf_k: int = 30,
    ) -> list[RetrievedChunk]:
        """
        执行可配置消融的混合检索流程（便于直接开展 Baseline vs. Full 对比评测）。
        """
        sub_queries = self.rewriter.rewrite(query) if enable_multi_query else [query.strip()]
        recall_pool = max(top_k * 2, 10)

        merged: dict[str, RetrievedChunk] = {}

        for sq in sub_queries:
            # 1. Qdrant 稠密向量召回
            dense_hits = self._dense_search_single(sq, top_k=recall_pool, category=category)
            for rank, (doc, score) in enumerate(dense_hits, start=1):
                chunk = merged.get(doc.content_hash)
                if chunk is None:
                    chunk = RetrievedChunk(
                        doc_id=doc.doc_id,
                        title=doc.title,
                        category=doc.category,
                        year=doc.year,
                        content=doc.content,
                        content_hash=doc.content_hash,
                    )
                    merged[doc.content_hash] = chunk
                chunk.dense_score = max(chunk.dense_score, round(score, 4))
                chunk.rrf_score += 1.0 / (rrf_k + rank)
                if sq not in chunk.matched_subqueries:
                    chunk.matched_subqueries.append(sq)

            # 2. BM25 稀疏召回
            if enable_bm25:
                bm25_hits = self._bm25_search_single(sq, top_k=recall_pool, category=category)
                for rank, (doc, score) in enumerate(bm25_hits, start=1):
                    chunk = merged.get(doc.content_hash)
                    if chunk is None:
                        chunk = RetrievedChunk(
                            doc_id=doc.doc_id,
                            title=doc.title,
                            category=doc.category,
                            year=doc.year,
                            content=doc.content,
                            content_hash=doc.content_hash,
                        )
                        merged[doc.content_hash] = chunk
                    chunk.bm25_score = max(chunk.bm25_score, round(score, 4))
                    chunk.rrf_score += 1.15 / (rrf_k + rank)
                    if sq not in chunk.matched_subqueries:
                        chunk.matched_subqueries.append(sq)

        candidates = list(merged.values())
        for c in candidates:
            c.rrf_score = round(c.rrf_score, 4)

        if enable_rerank and candidates:
            candidates = self._rerank_candidates(query, sub_queries, candidates)
        else:
            candidates.sort(
                key=lambda x: (x.rrf_score if enable_bm25 or enable_multi_query else x.dense_score),
                reverse=True,
            )

        return candidates[:top_k]