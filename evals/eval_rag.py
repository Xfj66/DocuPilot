from src.rag.hybrid_retriever import HybridRAGEngine

# (用户真实口语/复合查询, 标准答案必须命中的 doc_id 集合)
RAG_EVAL_DATASET: list[tuple[str, set[str]]] = [
    ("国奖申请需要发什么级别的文章，绩点有什么门槛？", {"pol_nat_scholarship_2026"}),
    ("研一拿一等学业奖和二等学业奖在科研加分上有什么区别？", {"pol_acad_scholarship_1st", "pol_acad_scholarship_2nd"}),
    ("2025版和2026版培养方案对专硕企业实践时长改动大吗？", {"pol_curriculum_2025", "pol_curriculum_2026"}),
    ("去北京出差报销住宿费每天最高能报多少钱？", {"pol_travel_reimburse"}),
    ("实验室寄样本走冷链运输，报销需要多准备什么材料？", {"pol_coldchain_reimburse"}),
    ("寒假回老家异地看病忘记备案，报销比例会少多少？", {"pol_insurance_medical"}),
    ("对比一下校内医保和商保在住院报销上的不同点", {"pol_insurance_medical", "pol_insurance_commercial"}),
    ("暑假图书馆几点开门，借书到期了怎么算？", {"pol_library_rules"}),
    ("硕士论文盲审前查重要求低于百分之多少？", {"pol_thesis_blind_review"}),
    ("生病赶不上期末考，缓考最晚提前几天交申请？", {"pol_deferred_exam"}),
    ("实习投简历要开证明和中英文成绩单，去哪打印最快？", {"sop_transcript_cert"}),
    ("宿舍半夜空调漏水把电脑淹了，报修能加急吗？", {"sop_dorm_repair"}),
    ("主楼研讨室和图书馆研修间预约规则有啥不一样？", {"sop_meeting_room"}),
    ("外出参加学术会议请假五天需要谁审批，回来要销假吗？", {"sop_leave_request"}),
    ("怎么开通科研室门禁，刷卡前要考安全试吗？", {"sop_lab_access"}),
    ("选课系统一直报错502进不去怎么办？", {"it_error_502_portal"}),
    ("食堂窗口多扣钱了，退费大概多久能核查完？", {"it_campus_card_refund"}),
    ("实验室突然断网训练中断了，找网络中心多久能响应？", {"it_network_outage"}),
    ("2026版学硕总学分降到了多少，有没有大模型课程？", {"pol_curriculum_2026"}),
    ("挂科之后还能不能评二等学业奖？", {"pol_acad_scholarship_2nd"}),
    ("商保意外门急诊起付线和年度最高赔付额是多少？", {"pol_insurance_commercial"}),
    ("校园卡实体卡免密限额和虚拟电子卡上限分别是多少？", {"sop_lab_access"}),
    ("普通快递和冷链样品运输在报销凭证上的差异", {"pol_coldchain_reimburse"}),
    ("图书馆借书逾期一天扣多少钱，超额会停借吗？", {"pol_library_rules"}),
    ("国奖每年几月截止提交，公示几天？", {"pol_nat_scholarship_2026"}),
]


def evaluate_config(
    engine: HybridRAGEngine,
    *,
    enable_multi_query: bool,
    enable_bm25: bool,
    enable_rerank: bool,
    top_k: int = 5,
) -> dict[str, float]:
    total = len(RAG_EVAL_DATASET)
    recall_sum = 0.0
    mrr_sum = 0.0
    hit_count = 0

    for query, gold_ids in RAG_EVAL_DATASET:
        results = engine.retrieve(
            query,
            top_k=top_k,
            enable_multi_query=enable_multi_query,
            enable_bm25=enable_bm25,
            enable_rerank=enable_rerank,
        )
        retrieved_ids = [r.doc_id for r in results]

        # Recall@K
        matched = len(set(retrieved_ids) & gold_ids)
        recall_sum += matched / len(gold_ids)

        # Hit@K & MRR@K
        first_rank = None
        for idx, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in gold_ids:
                first_rank = idx
                break
        if first_rank is not None:
            hit_count += 1
            mrr_sum += 1.0 / first_rank

    return {
        "recall_at_5": round(recall_sum / total * 100, 2),
        "mrr_at_5": round(mrr_sum / total * 100, 2),
        "hit_at_5": round(hit_count / total * 100, 2),
    }


def main() -> None:
    engine = HybridRAGEngine(prefer_memory_qdrant=True)
    doc_count = engine.load_seed_knowledge_base()

    configs = [
        ("Dense-Only Baseline (单查询 Qdrant)", False, False, False),
        ("Hybrid (Qdrant + BM25 + RRF)", False, True, False),
        ("Full RAG (Multi-Query + Hybrid + Rerank)", True, True, True),
    ]

    print(f"\n=== DocuPilot 混合 RAG 离线评测（知识库 {doc_count} 篇 | 评测查询 {len(RAG_EVAL_DATASET)} 条）===\n")
    print("| 检索配置 | Recall@5 | MRR@5 | Hit@5 |")
    print("| :--- | :---: | :---: | :---: |")

    baseline = None
    full = None
    for label, mq, bm25, rerank in configs:
        m = evaluate_config(
            engine,
            enable_multi_query=mq,
            enable_bm25=bm25,
            enable_rerank=rerank,
        )
        if baseline is None:
            baseline = m
        full = m
        print(f"| {label} | {m['recall_at_5']:.2f}% | {m['mrr_at_5']:.2f}% | {m['hit_at_5']:.2f}% |")

    assert baseline is not None and full is not None
    print(
        f"\n相对单路稠密基线提升：Recall@5 +{full['recall_at_5'] - baseline['recall_at_5']:.2f}% | "
        f"MRR@5 +{full['mrr_at_5'] - baseline['mrr_at_5']:.2f}% | "
        f"Hit@5 +{full['hit_at_5'] - baseline['hit_at_5']:.2f}%"
    )


if __name__ == "__main__":
    main()