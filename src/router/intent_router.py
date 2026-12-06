import json
import math
import re
from collections import Counter
from enum import Enum
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.core.config import Settings, get_settings


class IntentType(str, Enum):
    """DocuPilot 支持的五类细粒度业务意图。"""

    POLICY_QA = "policy_qa"                  # 政策制度与信息查询
    MULTI_DOC_COMPARE = "multi_doc_compare"  # 跨文档/多条件对比分析
    SERVICE_TICKET = "service_ticket"        # 业务办理与工单提交
    COMPLAINT_URGENT = "complaint_urgent"    # 异常投诉与紧急反馈
    HUMAN_HANDOFF = "human_handoff"          # 明确转人工客服


class IntentDecision(BaseModel):
    """意图路由器的结构化输出。"""

    primary_intent: IntentType
    secondary_intents: list[IntentType] = Field(default_factory=list)
    is_compound: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
    scores: dict[str, float] = Field(default_factory=dict)
    extracted_entities: dict[str, str] = Field(default_factory=dict)
    route_target: str = ""
    reasoning: str = ""


# 意图 -> 下游 SubAgent 路由映射表
INTENT_TO_AGENT: dict[IntentType, str] = {
    IntentType.POLICY_QA: "knowledge_qa_agent",
    IntentType.MULTI_DOC_COMPARE: "comparison_analyst_agent",
    IntentType.SERVICE_TICKET: "ticket_action_agent",
    IntentType.COMPLAINT_URGENT: "emergency_triage_agent",
    IntentType.HUMAN_HANDOFF: "human_escalation_queue",
}

# 各意图的正则模式库（第一路：高精度模式匹配）
INTENT_PATTERNS: dict[IntentType, list[re.Pattern[str]]] = {
    IntentType.HUMAN_HANDOFF: [
        re.compile(r"(转人工|人工客服|人工服务|找客服|真人客服|专员联系|人工处理)"),
    ],
    IntentType.COMPLAINT_URGENT: [
        re.compile(r"(投诉|举报|态度差|乱收费|多扣费|系统崩溃|报错|无法登录|严重不满|太慢了|加急处理)"),
    ],
    IntentType.MULTI_DOC_COMPARE: [
        re.compile(r"(区别|对比|比较|差异|不同点|哪个更|各自要求|2024.*2025|2025.*2026|和.*相比)"),
    ],
    IntentType.SERVICE_TICKET: [
        re.compile(r"(申请|办理|提交|报修|请假|开具|预约|补办|修改|变更|重置|退费|登记|绑定|开通|帮我填)"),
    ],
    IntentType.POLICY_QA: [
        re.compile(
            r"(怎么|如何|多少|几天|多少个|多长时间|多久|有哪些|是什么|什么标准|需要哪些|"
            r"是否|能不能|可以吗|怎么算|条件|标准|截止时间|规定|政策|流程是什么|在哪里|什么时候|是否需要)"
        ),
    ],
}

# 强对比信号：出现即说明是多文档/多条件对比，句中"预约/申请"等多为对比对象而非办理动作
COMPARE_STRONG_RE = re.compile(r"(对比|比较|区别|差异|不同点|相比|哪个更|各自)")

# 疑问信号：政策查询通常以"几天/多少/是什么/需要哪些"等收尾
QUESTION_HINT_RE = re.compile(
    r"(几天|多少个|多长时间|多久|有哪些|是什么|什么标准|需要哪些|是否|能不能|可以吗|"
    r"怎么算|多少|如何|怎么|条件|标准|规定|政策|流程|要求)"
)

# 显式办理诉求：用户明确要求代为办理，而非询问规定
ACTION_STRONG_RE = re.compile(r"(帮我|我要|请帮我|麻烦帮我|代办|给我办|给我开|帮我办)")

# 明确执行动作：出现这些动词（配合"帮我/我要/顺便"）时，"对比"与"办理"可构成复合意图
ACTION_EXECUTE_RE = re.compile(r"(提交|办理|报修|登记|补办|帮我|我要|顺便|走一下流程|给我开)")

# 紧急投诉的复合判别：问题信号 与 紧迫信号 同时出现才判定为紧急投诉（避免普通报修被误升级）
URGENCY_RE = re.compile(r"(加急|尽快|马上|立刻|立即|赶紧|急需|快来|紧急)")
PROBLEM_RE = re.compile(r"(故障|断网|漏水|漏电|扣费|扣款|崩溃|报错|无法|不能|中断|丢失|晚点|态度差)")

# 各意图的典型语义原型库（第二路：N-gram 向量余弦相似度原型）
INTENT_PROTOTYPES: dict[IntentType, list[str]] = {
    IntentType.POLICY_QA: [
        "国家奖学金和学业奖学金的评选条件与成绩排名要求是什么",
        "实验室科研经费报销需要准备哪些发票和审批材料",
        "图书馆借阅逾期罚款标准以及寒暑假借书规则说明",
        "研究生毕业论文盲审时间节点与学术成果发表要求",
    ],
    IntentType.MULTI_DOC_COMPARE: [
        "对比一下一等奖学金和二等奖学金在绩点与科研加分上的区别",
        "2025版培养方案和2026版培养方案在学分要求上有哪些差异",
        "校内医保报销和商业补充保险的理赔范围有什么不同",
        "专硕和学硕在实习时长与毕业答辩标准上的具体比较",
    ],
    IntentType.SERVICE_TICKET: [
        "帮我提交一张宿舍空调不制冷的维修工单",
        "我要申请开具一份中英文对照的在读证明与成绩单",
        "请帮我办理下周三到周五的因公出差请假登记",
        "帮我预约明天下午两点主楼三层的研讨室",
    ],
    IntentType.COMPLAINT_URGENT: [
        "校园卡刚刚在食堂重复扣款两次了，请立刻核查退款",
        "教务选课系统一直报错502根本进不去，急需技术处理",
        "上次提交的报修单拖了一周没人管，我要投诉响应效率",
        "网络中心断网导致实验数据上传中断，请加急排查故障",
    ],
    IntentType.HUMAN_HANDOFF: [
        "机器人听不懂我的问题，请直接帮我转接人工客服",
        "这个情况比较特殊，我需要和教务处老师真人沟通",
        "转人工处理，不要自动回复",
        "请安排值班专员电话联系我",
    ],
}


def _char_ngram_vector(text: str, n_range: tuple[int, int] = (1, 2)) -> Counter[str]:
    """构建轻量级字符 N-gram 词频向量（天然适配中文无分词场景，毫秒级零依赖）。"""
    cleaned = re.sub(r"\s+", "", text.lower())
    vec: Counter[str] = Counter()
    for n in range(n_range[0], n_range[1] + 1):
        for i in range(max(0, len(cleaned) - n + 1)):
            vec[cleaned[i : i + n]] += 1
    return vec


def _cosine_similarity(v1: Counter[str], v2: Counter[str]) -> float:
    if not v1 or not v2:
        return 0.0
    common = set(v1.keys()) & set(v2.keys())
    dot = sum(v1[k] * v2[k] for k in common)
    norm1 = math.sqrt(sum(c * c for c in v1.values()))
    norm2 = math.sqrt(sum(c * c for c in v2.values()))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot / (norm1 * norm2)


class ThreeWayIntentRouter:
    """
    三路融合细粒度意图路由器：
    1. Pattern 规则匹配（高精度捕捉显式动作与紧急信号）
    2. Semantic 语义原型相似度（捕捉长尾同义表达）
    3. LLM Few-Shot 语义理解（支持在线大模型，无 Key 时自动平滑回退）
    """

    def __init__(self, settings: Settings | None = None, llm_client: Any | None = None) -> None:
        self.settings = settings or get_settings()
        self._llm_client = llm_client
        self._prototype_vecs: dict[IntentType, list[Counter[str]]] = {
            intent: [_char_ngram_vector(sample) for sample in samples]
            for intent, samples in INTENT_PROTOTYPES.items()
        }

    def _get_llm(self) -> Any | None:
        if self._llm_client is not None:
            return self._llm_client
        if not self.settings.llm_api_key:
            return None
        from langchain_openai import ChatOpenAI

        self._llm_client = ChatOpenAI(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
            model=self.settings.llm_model,
            temperature=0.0,
            timeout=self.settings.llm_timeout_sec,
        )
        return self._llm_client

    def score_by_pattern(self, query: str) -> dict[IntentType, float]:
        """第一路：关键词与正则模式打分（支持多信号命中叠加，支持复合语句检测）。"""
        raw_scores: dict[IntentType, float] = {intent: 0.0 for intent in IntentType}
        for intent, patterns in INTENT_PATTERNS.items():
            hits = sum(len(p.findall(query)) for p in patterns)
            if hits > 0:
                raw_scores[intent] = min(1.0, 0.65 + 0.20 * (hits - 1))

        # 对比强信号：压制将其对比对象误判为"办理动作"的 service_ticket
        if COMPARE_STRONG_RE.search(query):
            raw_scores[IntentType.MULTI_DOC_COMPARE] = max(
                raw_scores[IntentType.MULTI_DOC_COMPARE], 0.9
            )
            raw_scores[IntentType.POLICY_QA] *= 0.5
            # 若同时出现明确的执行动作（"顺便提交/帮我办理…"），保留 service_ticket 以支持复合并行
            if ACTION_EXECUTE_RE.search(query):
                raw_scores[IntentType.SERVICE_TICKET] *= 0.7
            else:
                raw_scores[IntentType.SERVICE_TICKET] *= 0.2

        # 疑问式政策咨询：含"几天/多少/是什么…"且无显式代办诉求时，弱化并提升 policy_qa
        if (
            QUESTION_HINT_RE.search(query)
            and not ACTION_STRONG_RE.search(query)
            and not COMPARE_STRONG_RE.search(query)
        ):
            raw_scores[IntentType.SERVICE_TICKET] *= 0.3
            raw_scores[IntentType.POLICY_QA] = max(raw_scores[IntentType.POLICY_QA], 0.7)

        # 紧急投诉：问题信号 + 紧迫/情绪信号 同时出现才升级，抑制普通报修误判
        if (
            PROBLEM_RE.search(query)
            and (URGENCY_RE.search(query) or re.search(r"(投诉|举报|态度差|严重不满|太慢)", query))
        ):
            raw_scores[IntentType.COMPLAINT_URGENT] = max(
                raw_scores[IntentType.COMPLAINT_URGENT], 0.85
            )

        total = sum(raw_scores.values())
        if total == 0.0:
            # 默认弱倾向于 policy_qa
            raw_scores[IntentType.POLICY_QA] = 0.4
            return raw_scores
        return {k: round(v / total, 4) for k, v in raw_scores.items()}

    def score_by_semantic(self, query: str) -> dict[IntentType, float]:
        """第二路：与意图语义原型库计算最高余弦相似度并做温度归一化。"""
        q_vec = _char_ngram_vector(query)
        sims: dict[IntentType, float] = {}
        for intent, proto_list in self._prototype_vecs.items():
            best_sim = max(_cosine_similarity(q_vec, p_vec) for p_vec in proto_list)
            sims[intent] = best_sim

        # 纯对比查询（无并行办理诉求）时，"A和B…哪个/各自/区别" 类句式在特征上更接近对比意图
        if COMPARE_STRONG_RE.search(query) and not ACTION_EXECUTE_RE.search(query):
            sims[IntentType.MULTI_DOC_COMPARE] *= 1.9

        # Softmax 锐化突出最相似意图
        exp_scores = {k: math.exp(v * 6.0) for k, v in sims.items()}
        denom = sum(exp_scores.values()) or 1.0
        return {k: round(v / denom, 4) for k, v in exp_scores.items()}

    def score_by_llm(
        self,
        query: str,
        pattern_scores: dict[IntentType, float],
        semantic_scores: dict[IntentType, float],
    ) -> dict[IntentType, float]:
        """
        第三路：LLM Few-Shot 意图置信度分布；
        若未配置 API Key 或调用超时，基于前两路交叉一致性做校准回退。
        """
        llm = self._get_llm()
        if llm is None:
            # 离线校准回退：融合规则与语义得分并强化高置信主意图
            blended = {
                intent: 0.55 * pattern_scores[intent] + 0.45 * semantic_scores[intent]
                for intent in IntentType
            }
            total = sum(blended.values()) or 1.0
            return {k: round(v / total, 4) for k, v in blended.items()}

        sys_prompt = (
            "你是企业与高校智能助手的意图分类器。请严格输出 JSON 格式，包含字段 `scores`，"
            "键为以下 5 个意图之一：policy_qa, multi_doc_compare, service_ticket, "
            "complaint_urgent, human_handoff，值为 0~1 的置信度且总和为 1.0。"
        )
        few_shot = (
            '示例1："奖学金申请截止到什么时候？" -> {"scores":{"policy_qa":0.92,"multi_doc_compare":0.02,"service_ticket":0.04,"complaint_urgent":0.01,"human_handoff":0.01}}\n'
            '示例2："帮我对比一等和二等奖学金并提交申请" -> {"scores":{"policy_qa":0.10,"multi_doc_compare":0.48,"service_ticket":0.40,"complaint_urgent":0.01,"human_handoff":0.01}}'
        )
        try:
            resp = llm.invoke(
                [
                    SystemMessage(content=sys_prompt),
                    HumanMessage(content=f"{few_shot}\n当前输入：{query}"),
                ]
            )
            content = str(resp.content).strip()
            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            parsed = json.loads(json_match.group(0) if json_match else content)
            raw = parsed.get("scores", {})
            scores = {intent: float(raw.get(intent.value, 0.0)) for intent in IntentType}
            total = sum(scores.values())
            if total > 0:
                return {k: round(v / total, 4) for k, v in scores.items()}
        except Exception:
            pass

        # 网络异常平滑回退
        return {
            intent: round(0.5 * pattern_scores[intent] + 0.5 * semantic_scores[intent], 4)
            for intent in IntentType
        }

    @staticmethod
    def extract_entities(query: str) -> dict[str, str]:
        """抽取关键业务实体（年份、金额、地点/楼栋、系统模块），辅助下游检索与工单填单。"""
        entities: dict[str, str] = {}
        years = re.findall(r"(202\d)", query)
        if years:
            entities["years"] = ",".join(dict.fromkeys(years))

        location = re.search(r"([主东研南北]楼|[A-Za-z0-9]+栋|\d+层|\d+室|食堂|图书馆|宿舍)", query)
        if location:
            entities["location"] = location.group(1)

        topic = re.search(r"(奖学金|报销|请假|报修|选课|成绩单|在读证明|医保|答辩|校园卡)", query)
        if topic:
            entities["domain_topic"] = topic.group(1)

        return entities

    def route(self, query: str) -> IntentDecision:
        """执行三路加权融合投票，输出主意图、并行辅意图与下游路由目标。"""
        w_pat = self.settings.router_weight_pattern
        w_sem = self.settings.router_weight_semantic
        w_llm = self.settings.router_weight_llm

        p_scores = self.score_by_pattern(query)
        s_scores = self.score_by_semantic(query)
        l_scores = self.score_by_llm(query, p_scores, s_scores)

        fused: dict[IntentType, float] = {}
        for intent in IntentType:
            fused[intent] = round(
                w_pat * p_scores[intent] + w_sem * s_scores[intent] + w_llm * l_scores[intent],
                4,
            )

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        primary_intent, top_score = ranked[0]

        # 检测复合查询（例如"对比政策 + 提交工单"同时高分命中）
        secondary_intents: list[IntentType] = []
        for intent, score in ranked[1:]:
            if (
                score >= self.settings.router_compound_threshold
                and intent != IntentType.HUMAN_HANDOFF
                and p_scores[intent] > 0.15
            ):
                secondary_intents.append(intent)

        # 复合句中的对比+办理：即便次级被主意图压制，只要两路信号同时存在也应并行调度
        if (
            not secondary_intents
            and primary_intent == IntentType.MULTI_DOC_COMPARE
            and ACTION_EXECUTE_RE.search(query)
            and p_scores[IntentType.SERVICE_TICKET] >= 0.2
        ):
            secondary_intents.append(IntentType.SERVICE_TICKET)

        is_compound = len(secondary_intents) > 0
        entities = self.extract_entities(query)

        return IntentDecision(
            primary_intent=primary_intent,
            secondary_intents=secondary_intents,
            is_compound=is_compound,
            confidence=min(1.0, top_score),
            scores={k.value: v for k, v in ranked},
            extracted_entities=entities,
            route_target=INTENT_TO_AGENT[primary_intent],
            reasoning=(
                f"主意图 `{primary_intent.value}`（置信度 {top_score:.2f}）"
                + (
                    f"，检测到复合并行子意图 {[i.value for i in secondary_intents]}"
                    if is_compound
                    else ""
                )
            ),
        )