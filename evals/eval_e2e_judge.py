import asyncio
import json
import re
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agents.orchestrator import DocuPilotOrchestrator
from src.core.config import Settings, get_settings


class JudgeScore(BaseModel):
    """四维回复质量评分（1-5分）。"""

    relevance: float = Field(ge=1.0, le=5.0)
    accuracy: float = Field(ge=1.0, le=5.0)
    completeness: float = Field(ge=1.0, le=5.0)
    usefulness: float = Field(ge=1.0, le=5.0)
    judge_mode: str = "deterministic_rubric"
    suggestion: str = ""

    @property
    def overall(self) -> float:
        return round((self.relevance + self.accuracy + self.completeness + self.usefulness) / 4.0, 2)


# 15 条覆盖全部 5 类意图、复合查询与紧急升级的端到端测试集
E2E_BENCHMARK: list[dict[str, Any]] = [
    {
        "case_id": "E2E-01",
        "query": "国家奖学金硕士每年多少钱，申请绩点排名要求是多少？",
        "expected_intent": "policy_qa",
        "must_facts": ["20000", "15%"],
        "expect_citation": True,
    },
    {
        "case_id": "E2E-02",
        "query": "对比一下2025版和2026版硕士培养方案在学分和专硕实践时长上的区别",
        "expected_intent": "multi_doc_compare",
        "must_facts": ["32学分", "30学分", "6个月", "8个月"],
        "expect_citation": True,
    },
    {
        "case_id": "E2E-03",
        "query": "帮我提交一张东区3栋宿舍空调漏水的维修申请工单",
        "expected_intent": "service_ticket",
        "must_facts": ["TK-", "3栋"],
        "expect_ticket": True,
    },
    {
        "case_id": "E2E-04",
        "query": "食堂窗口刚才重复扣费了，我要投诉并立刻核查退款！",
        "expected_intent": "complaint_urgent",
        "must_facts": ["EMG-", "24小时"],
        "expect_escalated": True,
    },
    {
        "case_id": "E2E-05",
        "query": "机器人回答解决不了我的学籍问题，请直接转人工客服",
        "expected_intent": "human_handoff",
        "must_facts": ["ESC-", "人工"],
        "expect_escalated": True,
    },
    {
        "case_id": "E2E-06",
        "query": "请帮我对比一等和二等学业奖学金的区别，顺便帮我提交奖学金申请",
        "expected_intent": "multi_doc_compare",
        "expect_compound": True,
        "must_facts": ["12000", "8000", "TK-"],
        "expect_ticket": True,
    },
    {
        "case_id": "E2E-07",
        "query": "去北京出差报销住宿费每天最高标准是多少，返校后几天内提交？",
        "expected_intent": "policy_qa",
        "must_facts": ["450", "15日"],
        "expect_citation": True,
    },
    {
        "case_id": "E2E-08",
        "query": "寄送生物冷链样品报销比普通快递多需要哪些证明材料？",
        "expected_intent": "policy_qa",
        "must_facts": ["冷链温控", "验收单"],
        "expect_citation": True,
    },
    {
        "case_id": "E2E-09",
        "query": "对比校内基本医保和商业补充保险在住院报销上的不同点",
        "expected_intent": "multi_doc_compare",
        "must_facts": ["65%", "80%"],
        "expect_citation": True,
    },
    {
        "case_id": "E2E-10",
        "query": "硕士毕业论文盲审前查重复制比要求低于多少？",
        "expected_intent": "policy_qa",
        "must_facts": ["15%", "3月15日"],
        "expect_citation": True,
    },
    {
        "case_id": "E2E-11",
        "query": "生病不能参加期末考试，缓考申请最晚提前几天提交？",
        "expected_intent": "policy_qa",
        "must_facts": ["3个工作日", "诊断证明"],
        "expect_citation": True,
    },
    {
        "case_id": "E2E-12",
        "query": "我要申请开具一份中英文对照成绩单用于投递简历",
        "expected_intent": "service_ticket",
        "must_facts": ["TK-", "成绩单"],
        "expect_ticket": True,
    },
    {
        "case_id": "E2E-13",
        "query": "教务选课系统报错502根本无法登录，请加急排查！",
        "expected_intent": "complaint_urgent",
        "must_facts": ["P0", "502"],
        "expect_escalated": True,
    },
    {
        "case_id": "E2E-14",
        "query": "对比主楼研讨室和图书馆研修间的最长预约时长和签到规则差异",
        "expected_intent": "multi_doc_compare",
        "must_facts": ["4小时", "2小时", "15分钟"],
        "expect_citation": True,
    },
    {
        "case_id": "E2E-15",
        "query": "实验室服务器突然断网导致训练中断，请马上安排工程师处理！",
        "expected_intent": "complaint_urgent",
        "must_facts": ["P0", "30分钟"],
        "expect_escalated": True,
    },
]


class E2EJudgeEvaluator:
    """
    四维端到端裁判评测器：
    - 若配置 LLM_API_KEY 且启用 use_llm_judge=True，调用大模型裁判执行 LLM-as-a-Judge 评分；
    - 离线环境使用确定性多维细则裁判，确保 CI 回归可复现且零成本。
    """

    def __init__(self, settings: Settings | None = None, *, use_llm_judge: bool = False) -> None:
        self.settings = settings or get_settings()
        self.use_llm_judge = use_llm_judge and bool(self.settings.llm_api_key)
        self._llm = None

    def _get_llm(self) -> Any | None:
        if not self.use_llm_judge:
            return None
        if self._llm is None:
            from langchain_openai import ChatOpenAI

            self._llm = ChatOpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                model=self.settings.llm_model,
                temperature=0.0,
                timeout=self.settings.llm_timeout_sec,
            )
        return self._llm

    @staticmethod
    def _deterministic_judge(case: dict[str, Any], result: dict[str, Any]) -> JudgeScore:
        answer = result.get("final_answer", "")
        decision = result["intent_decision"]
        citations = result.get("citations", [])
        ticket_info = result.get("ticket_info")
        escalated = bool(result.get("escalated", False))
        skills = result.get("activated_skills", [])

        intent_ok = decision["primary_intent"] == case["expected_intent"]
        must_facts: list[str] = case.get("must_facts", [])
        fact_hits = sum(1 for f in must_facts if f.lower() in answer.lower())
        fact_ratio = fact_hits / max(1, len(must_facts))

        # 1. 相关性（意图准确 + 复合路由命中 + 激活技能匹配）
        relevance = 5.0 if intent_ok else 2.5
        if case.get("expect_compound") and not decision.get("is_compound"):
            relevance -= 1.0
        if not skills:
            relevance -= 0.5

        # 2. 准确性（关键事实覆盖 + 引用/工单状态吻合）
        accuracy = 2.0 + 3.0 * fact_ratio
        if case.get("expect_escalated") and not escalated:
            accuracy -= 1.0
        if case.get("expect_ticket") and ticket_info is None:
            accuracy -= 1.0

        # 3. 完整性（所有必含要点齐全 + 引用溯源/结构化信息完整）
        completeness = 2.2 + 2.3 * fact_ratio
        if case.get("expect_citation") and citations:
            completeness += 0.5
        elif not case.get("expect_citation") and (ticket_info or escalated):
            completeness += 0.5

        # 4. 有用性（回答清晰可执行，给出明确单号、时效或下一步行动）
        usefulness = 4.0 + (0.6 if len(answer) >= 40 else 0.0) + (0.4 if (citations or ticket_info) else 0.0)
        if not intent_ok:
            usefulness -= 1.5

        def _clamp(v: float) -> float:
            return round(max(1.0, min(5.0, v)), 2)

        missing = [f for f in must_facts if f.lower() not in answer.lower()]
        suggestions: list[str] = []
        if not intent_ok:
            suggestions.append(
                f"意图误判为 {decision['primary_intent']}（期望 {case['expected_intent']}），建议扩充对应意图原型与模式权重"
            )
        if missing:
            suggestions.append(f"回答遗漏关键事实 {missing}，建议增加对应领域同义词或提高 Top-K 召回深度")
        if case.get("expect_compound") and not decision.get("is_compound"):
            suggestions.append("未触发复合意图并行调度，建议适当下调 router_compound_threshold")

        return JudgeScore(
            relevance=_clamp(relevance),
            accuracy=_clamp(accuracy),
            completeness=_clamp(completeness),
            usefulness=_clamp(usefulness),
            judge_mode="deterministic_rubric",
            suggestion="；".join(suggestions) if suggestions else "通过验收，无需调整。",
        )

    async def ajudge_case(self, case: dict[str, Any], result: dict[str, Any]) -> JudgeScore:
        llm = self._get_llm()
        if llm is None:
            return self._deterministic_judge(case, result)

        prompt = (
            "你是严谨的智能问答评测裁判。请根据用户问题、必含参考事实和系统实际回复，"
            "按 1~5 分对 relevance(相关性), accuracy(准确性), completeness(完整性), usefulness(有用性) 评分，"
            "并给出简短中文优化建议 `suggestion`。仅输出 JSON 对象。\n"
            f"用户问题：{case['query']}\n"
            f"期望核心事实：{case.get('must_facts', [])}\n"
            f"系统实际回复：{result.get('final_answer', '')}\n"
            f"工单/升级状态：ticket={result.get('ticket_info')}, escalated={result.get('escalated')}"
        )
        try:
            resp = await llm.ainvoke(
                [
                    SystemMessage(content="只输出标准 JSON，不要包含 Markdown 代码块之外的说明。"),
                    HumanMessage(content=prompt),
                ]
            )
            match = re.search(r"\{.*\}", str(resp.content), re.DOTALL)
            data = json.loads(match.group(0) if match else str(resp.content))
            return JudgeScore(
                relevance=float(data["relevance"]),
                accuracy=float(data["accuracy"]),
                completeness=float(data["completeness"]),
                usefulness=float(data["usefulness"]),
                judge_mode="llm_as_a_judge",
                suggestion=str(data.get("suggestion", "")),
            )
        except Exception:
            return self._deterministic_judge(case, result)


async def run_e2e_evaluation(
    *,
    use_llm_judge: bool = False,
    regression_min_score: float = 4.2,
    save_report_path: Path | None = Path("evals/e2e_report.json"),
) -> dict[str, Any]:
    """执行完整端到端评测、回归门控检查与优化建议汇总。"""
    orch = DocuPilotOrchestrator(prefer_local_infra=True, enable_llm_generation=use_llm_judge)
    evaluator = E2EJudgeEvaluator(use_llm_judge=use_llm_judge)

    case_reports: list[dict[str, Any]] = []
    intent_hits = 0

    for idx, case in enumerate(E2E_BENCHMARK, start=1):
        res = await orch.ainvoke(
            user_id=f"eval_user_{idx:02d}",
            session_id=f"eval_sess_{idx:02d}",
            query=case["query"],
        )
        score = await evaluator.ajudge_case(case, res)
        intent_match = res["intent_decision"]["primary_intent"] == case["expected_intent"]
        if intent_match:
            intent_hits += 1

        case_reports.append(
            {
                "case_id": case["case_id"],
                "intent_match": intent_match,
                "predicted_intent": res["intent_decision"]["primary_intent"],
                "expected_intent": case["expected_intent"],
                "scores": score.model_dump(),
                "overall": score.overall,
            }
        )

    total = len(case_reports)
    avg_rel = round(sum(r["scores"]["relevance"] for r in case_reports) / total, 2)
    avg_acc = round(sum(r["scores"]["accuracy"] for r in case_reports) / total, 2)
    avg_comp = round(sum(r["scores"]["completeness"] for r in case_reports) / total, 2)
    avg_use = round(sum(r["scores"]["usefulness"] for r in case_reports) / total, 2)
    avg_all = round(sum(r["overall"] for r in case_reports) / total, 2)
    intent_acc = round(intent_hits / total * 100, 2)

    low_cases = [r for r in case_reports if r["overall"] < regression_min_score]
    regression_passed = (avg_all >= regression_min_score) and (intent_acc >= 90.0)

    summary = {
        "total_cases": total,
        "intent_accuracy_pct": intent_acc,
        "avg_relevance": avg_rel,
        "avg_accuracy": avg_acc,
        "avg_completeness": avg_comp,
        "avg_usefulness": avg_use,
        "avg_overall": avg_all,
        "regression_threshold": regression_min_score,
        "regression_passed": regression_passed,
        "low_score_cases": low_cases,
        "details": case_reports,
    }

    if save_report_path is not None:
        save_report_path.parent.mkdir(parents=True, exist_ok=True)
        save_report_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return summary


def main() -> None:
    report = asyncio.run(run_e2e_evaluation(use_llm_judge=False))
    print(f"\n=== DocuPilot LLM-as-a-Judge 四维端到端评测报告（共 {report['total_cases']} 条）===\n")
    print("| 评测维度 | 得分 / 指标 | 回归门控状态 |")
    print("| :--- | :---: | :---: |")
    print(f"| 端到端意图路由准确率 | **{report['intent_accuracy_pct']}%** | {'PASS' if report['intent_accuracy_pct'] >= 90 else 'FAIL'} |")
    print(f"| 相关性 (Relevance) | **{report['avg_relevance']} / 5.0** | {'PASS' if report['avg_relevance'] >= 4.2 else 'WARN'} |")
    print(f"| 准确性 (Accuracy) | **{report['avg_accuracy']} / 5.0** | {'PASS' if report['avg_accuracy'] >= 4.2 else 'WARN'} |")
    print(f"| 完整性 (Completeness) | **{report['avg_completeness']} / 5.0** | {'PASS' if report['avg_completeness'] >= 4.2 else 'WARN'} |")
    print(f"| 有用性 (Usefulness) | **{report['avg_usefulness']} / 5.0** | {'PASS' if report['avg_usefulness'] >= 4.2 else 'WARN'} |")
    print(f"| 综合均分 (Overall) | **{report['avg_overall']} / 5.0** | {'PASS' if report['regression_passed'] else 'FAIL'} |")

    if report["low_score_cases"]:
        print("\n### 待优化样本与改进建议")
        for item in report["low_score_cases"]:
            print(f"- {item['case_id']} (均分 {item['overall']}): {item['scores']['suggestion']}")
    else:
        print("\n所有端到端回归样本均达标（>= 4.2 / 5.0）。")


if __name__ == "__main__":
    main()