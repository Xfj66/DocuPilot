"""
一键运行全量离线评测，并把结果汇总写入单个可读文件。

用法：
    python -m evals.run_all_evals                 # 离线确定性裁判
    python -m evals.run_all_evals --llm-judge     # 若配置了 LLM_API_KEY 则用 LLM-as-a-Judge

输出：
    evals/EVALUATION_REPORT.md   人类可读的 Markdown 汇总报告
    evals/evaluation_report.json 机器可读的完整明细
"""

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

from src.router.intent_router import ThreeWayIntentRouter
from src.rag.hybrid_retriever import HybridRAGEngine
from evals.eval_intent import LABELED_DATASET
from evals.eval_rag import RAG_EVAL_DATASET
from evals.eval_e2e_judge import run_e2e_evaluation


def _run_intent_eval() -> dict:
    router = ThreeWayIntentRouter()
    total = len(LABELED_DATASET)
    pattern_hits = semantic_hits = fused_hits = 0
    misses: list[dict] = []
    for query, expected in LABELED_DATASET:
        p_scores = router.score_by_pattern(query)
        s_scores = router.score_by_semantic(query)
        decision = router.route(query)
        if max(p_scores.items(), key=lambda x: x[1])[0] == expected:
            pattern_hits += 1
        if max(s_scores.items(), key=lambda x: x[1])[0] == expected:
            semantic_hits += 1
        if decision.primary_intent == expected:
            fused_hits += 1
        else:
            misses.append({
                "query": query,
                "expected": expected.value,
                "predicted": decision.primary_intent.value,
            })
    p_acc = round(pattern_hits / total * 100, 2)
    s_acc = round(semantic_hits / total * 100, 2)
    f_acc = round(fused_hits / total * 100, 2)
    return {
        "total": total,
        "pattern_acc": p_acc,
        "semantic_acc": s_acc,
        "fused_acc": f_acc,
        "best_single": max(p_acc, s_acc),
        "gain_over_best_single": round(f_acc - max(p_acc, s_acc), 2),
        "misses": misses,
    }


def _run_rag_eval() -> dict:
    engine = HybridRAGEngine(prefer_memory_qdrant=True)
    doc_count = engine.load_seed_knowledge_base()
    total = len(RAG_EVAL_DATASET)
    configs = [
        ("Dense-Only Baseline (单查询 Qdrant)", False, False, False),
        ("Hybrid (Qdrant + BM25 + RRF)", False, True, False),
        ("Full RAG (Multi-Query + Hybrid + Rerank)", True, True, True),
    ]

    def evaluate_config(*, mq: bool, bm25: bool, rerank: bool, top_k: int = 5) -> dict:
        recall_sum = mrr_sum = 0.0
        hit = 0
        for query, gold_ids in RAG_EVAL_DATASET:
            results = engine.retrieve(
                query, top_k=top_k,
                enable_multi_query=mq, enable_bm25=bm25, enable_rerank=rerank,
            )
            retrieved_ids = [r.doc_id for r in results]
            recall_sum += len(set(retrieved_ids) & gold_ids) / len(gold_ids)
            for idx, doc_id in enumerate(retrieved_ids, start=1):
                if doc_id in gold_ids:
                    hit += 1
                    mrr_sum += 1.0 / idx
                    break
        return {
            "recall_at_5": round(recall_sum / total * 100, 2),
            "mrr_at_5": round(mrr_sum / total * 100, 2),
            "hit_at_5": round(hit / total * 100, 2),
        }

    rows = []
    for label, mq, bm25, rerank in configs:
        m = evaluate_config(mq=mq, bm25=bm25, rerank=rerank)
        rows.append({"config": label, **m})
    baseline, full = rows[0], rows[-1]
    return {
        "doc_count": doc_count,
        "query_count": total,
        "configs": rows,
        "delta_full_vs_baseline": {
            "recall_at_5": round(full["recall_at_5"] - baseline["recall_at_5"], 2),
            "mrr_at_5": round(full["mrr_at_5"] - baseline["mrr_at_5"], 2),
            "hit_at_5": round(full["hit_at_5"] - baseline["hit_at_5"], 2),
        },
    }


def _render_markdown(intent: dict, rag: dict, e2e: dict, *, judge_mode: str) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    judge_lower = judge_mode.lower()
    lines: list[str] = []
    lines.append("# DocuPilot 评测报告")
    lines.append("")
    lines.append(f"- 生成时间：{now}")
    lines.append(f"- 裁判模式：`{judge_mode}`")
    lines.append("")

    # 1. 意图识别
    lines.append("## 1. 意图识别（三路加权融合）")
    lines.append("")
    lines.append(f"样本总数：{intent['total']}")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("| :--- | :---: |")
    lines.append(f"| 单一规则匹配准确率 | {intent['pattern_acc']:.2f}% |")
    lines.append(f"| 单一语义原型准确率 | {intent['semantic_acc']:.2f}% |")
    lines.append(f"| **三路融合准确率** | **{intent['fused_acc']:.2f}%** |")
    lines.append(f"| 融合较最优单路提升 | +{intent['gain_over_best_single']:.2f}% |")
    lines.append("")
    if intent["misses"]:
        lines.append("误判样本：")
        for m in intent["misses"]:
            lines.append(f"- `{m['expected']}` ← 误判为 `{m['predicted']}`：{m['query']}")
    else:
        lines.append("无误判样本。")
    lines.append("")

    # 2. RAG
    lines.append("## 2. 混合 RAG 检索")
    lines.append("")
    lines.append(f"知识库文档：{rag['doc_count']} 篇；评测查询：{rag['query_count']} 条")
    lines.append("")
    lines.append("| 检索配置 | Recall@5 | MRR@5 | Hit@5 |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for row in rag["configs"]:
        lines.append(
            f"| {row['config']} | {row['recall_at_5']:.2f}% | {row['mrr_at_5']:.2f}% | {row['hit_at_5']:.2f}% |"
        )
    d = rag["delta_full_vs_baseline"]
    lines.append("")
    lines.append(
        f"Full RAG 相对稠密基线提升：Recall@5 +{d['recall_at_5']:.2f}% | "
        f"MRR@5 +{d['mrr_at_5']:.2f}% | Hit@5 +{d['hit_at_5']:.2f}%"
    )
    lines.append("")

    # 3. 端到端四维裁判
    lines.append("## 3. 端到端四维评测（LLM-as-a-Judge）")
    lines.append("")
    lines.append(f"端到端样本：{e2e['total_cases']} 条")
    lines.append("")
    lines.append("| 评测维度 | 得分 / 指标 | 回归门控 |")
    lines.append("| :--- | :---: | :---: |")
    lines.append(f"| 端到端意图路由准确率 | **{e2e['intent_accuracy_pct']:.2f}%** | {'PASS' if e2e['intent_accuracy_pct'] >= 90 else 'FAIL'} |")
    lines.append(f"| 相关性 (Relevance) | **{e2e['avg_relevance']:.2f} / 5.0** | {'PASS' if e2e['avg_relevance'] >= 4.2 else 'WARN'} |")
    lines.append(f"| 准确性 (Accuracy) | **{e2e['avg_accuracy']:.2f} / 5.0** | {'PASS' if e2e['avg_accuracy'] >= 4.2 else 'WARN'} |")
    lines.append(f"| 完整性 (Completeness) | **{e2e['avg_completeness']:.2f} / 5.0** | {'PASS' if e2e['avg_completeness'] >= 4.2 else 'WARN'} |")
    lines.append(f"| 有用性 (Usefulness) | **{e2e['avg_usefulness']:.2f} / 5.0** | {'PASS' if e2e['avg_usefulness'] >= 4.2 else 'WARN'} |")
    lines.append(f"| **综合均分** | **{e2e['avg_overall']:.2f} / 5.0** | {'PASS' if e2e['regression_passed'] else 'FAIL'} |")
    lines.append("")

    lines.append("### 逐条得分")
    lines.append("")
    lines.append("| 用例 | 意图命中 | Relevance | Accuracy | Completeness | Usefulness | 均分 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for det in e2e["details"]:
        s = det["scores"]
        lines.append(
            f"| {det['case_id']} | {'✓' if det['intent_match'] else '✗'} | "
            f"{s['relevance']:.1f} | {s['accuracy']:.1f} | {s['completeness']:.1f} | "
            f"{s['usefulness']:.1f} | {det['overall']:.2f} |"
        )
    lines.append("")

    if e2e["low_score_cases"]:
        lines.append("### 待优化样本与建议")
        lines.append("")
        for item in e2e["low_score_cases"]:
            lines.append(f"- **{item['case_id']}**（均分 {item['overall']}）：{item['scores']['suggestion']}")
        lines.append("")
    else:
        lines.append("所有端到端回归样本均达标（≥ 4.2 / 5.0）。")
        lines.append("")

    lines.append(f"> 裁判模式说明：`{judge_lower}`。确定性细则裁判为离线零成本；`llm_as_a_judge` 为真实大模型评分。")
    lines.append("")
    return "\n".join(lines)


async def main_async(*, use_llm_judge: bool, out_dir: Path) -> None:
    print("[1/3] 运行意图识别评测 ...")
    intent = _run_intent_eval()
    print(f"      融合准确率 {intent['fused_acc']:.2f}%")

    print("[2/3] 运行混合 RAG 评测 ...")
    rag = _run_rag_eval()
    print(f"      Full RAG Recall@5 {rag['configs'][-1]['recall_at_5']:.2f}%")

    print("[3/3] 运行端到端四维评测 ...")
    e2e = await run_e2e_evaluation(
        use_llm_judge=use_llm_judge,
        save_report_path=None,
    )
    judge_mode = e2e["details"][0]["scores"]["judge_mode"] if e2e["details"] else "deterministic_rubric"
    print(f"      意图准确率 {e2e['intent_accuracy_pct']:.2f}% | 综合均分 {e2e['avg_overall']:.2f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "evaluation_report.json"
    md_path = out_dir / "EVALUATION_REPORT.md"

    payload = {"generated_at": datetime.now().isoformat(), "judge_mode": judge_mode,
               "intent": intent, "rag": rag, "e2e": e2e}
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_render_markdown(intent, rag, e2e, judge_mode=judge_mode), encoding="utf-8")

    print(f"\n已写入：{md_path}")
    print(f"已写入：{json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DocuPilot 全量评测并汇总到单个文件")
    parser.add_argument("--llm-judge", action="store_true", help="使用 LLM-as-a-Judge（需配置 LLM_API_KEY）")
    parser.add_argument("--out-dir", default="evals", help="报告输出目录，默认 evals/")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    asyncio.run(main_async(use_llm_judge=args.llm_judge, out_dir=Path(args.out_dir)))


if __name__ == "__main__":
    main()
