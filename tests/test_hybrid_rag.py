from src.rag.hybrid_retriever import HybridRAGEngine, MultiQueryRewriter
from src.rag.seed_data import SEED_DOCUMENTS


def test_ingest_deduplicates_by_content_hash():
    """验证重复入库的相同文档会被内容哈希自动去重。"""
    engine = HybridRAGEngine(prefer_memory_qdrant=True)
    duplicated = [SEED_DOCUMENTS[0], SEED_DOCUMENTS[0], SEED_DOCUMENTS[1]]
    ingested = engine.ingest_documents(duplicated)
    assert ingested == 2


def test_multi_query_rewriter_expands_slang_and_comparisons():
    """验证口语缩写扩展与跨年份对比拆分子查询。"""
    rewriter = MultiQueryRewriter()

    sub_slang = rewriter.rewrite("国奖需要发什么文章？")
    assert len(sub_slang) >= 2
    assert any("国家奖学金" in q for q in sub_slang)

    sub_cmp = rewriter.rewrite("2025版和2026版培养方案有什么区别？")
    assert any("2025版" in q for q in sub_cmp)
    assert any("2026版" in q for q in sub_cmp)


def test_hybrid_retrieval_and_year_aware_reranking():
    """验证混合检索精准召回口语查询、跨文档对比与元数据过滤。"""
    engine = HybridRAGEngine(prefer_memory_qdrant=True)
    engine.load_seed_knowledge_base()

    # 1. 口语缩写 + 精确信息召回
    res_1 = engine.retrieve("国奖申请绩点排名要求是多少？", top_k=3)
    assert res_1[0].doc_id == "pol_nat_scholarship_2026"

    # 2. 跨年份多文档对比同时召回两版方案
    res_2 = engine.retrieve("对比2025版和2026版培养方案的学分与实践要求", top_k=5)
    top_ids = {r.doc_id for r in res_2}
    assert {"pol_curriculum_2025", "pol_curriculum_2026"}.issubset(top_ids)

    # 3. 分类元数据过滤
    res_3 = engine.retrieve("系统报错怎么处理", top_k=5, category="it_support")
    assert all(r.category == "it_support" for r in res_3)