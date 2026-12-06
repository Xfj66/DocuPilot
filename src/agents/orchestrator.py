import asyncio
import uuid
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src.core.config import Settings, get_settings
from src.memory.layered_memory import LayeredMemoryManager, MemoryContext
from src.rag.hybrid_retriever import HybridRAGEngine, RetrievedChunk
from src.router.intent_router import (
    INTENT_TO_AGENT,
    IntentDecision,
    IntentType,
    ThreeWayIntentRouter,
)
from src.skills.loader import DynamicSkillLoader


class SubAgentOutput(BaseModel):
    """单个专业子智能体的结构化执行结果。"""

    agent_name: str
    intent: str
    role: str  # "primary" | "secondary"
    activated_skills: list[str] = Field(default_factory=list)
    answer_section: str
    citations: list[dict[str, str]] = Field(default_factory=list)
    ticket_info: dict[str, Any] | None = None
    escalated: bool = False


class OrchestratorState(TypedDict, total=False):
    user_id: str
    session_id: str
    query: str
    intent_decision: dict[str, Any]
    memory_context: dict[str, Any]
    subagent_outputs: list[dict[str, Any]]
    activated_skills: list[str]
    citations: list[dict[str, str]]
    ticket_info: dict[str, Any] | None
    escalated: bool
    final_answer: str
    trace_steps: list[str]


class DocuPilotOrchestrator:
    """
    DocuPilot 主辅 Multi-Agent 编排引擎（基于 LangGraph StateGraph）：
    1. route_and_recall  : 三路加权意图路由 + 三级异步记忆并发召回
    2. dispatch_agents   : 按主/辅意图并行调度专业子 Agent + 动态 Skills 注入 + 混合 RAG 检索
    3. merge_and_persist : 多路结果归并去重 + 引用溯源 + 异步三级记忆回写
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        router: ThreeWayIntentRouter | None = None,
        rag_engine: HybridRAGEngine | None = None,
        skill_loader: DynamicSkillLoader | None = None,
        memory_manager: LayeredMemoryManager | None = None,
        enable_llm_generation: bool = False,
        prefer_local_infra: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.router = router or ThreeWayIntentRouter(self.settings)
        self.rag = rag_engine or HybridRAGEngine(
            self.settings, prefer_memory_qdrant=prefer_local_infra
        )
        if not self.rag._docs:
            self.rag.load_seed_knowledge_base()

        self.skills = skill_loader or DynamicSkillLoader()
        self.memory = memory_manager or LayeredMemoryManager(
            self.settings,
            embedder=self.rag.embedder,
            prefer_local_fallback=prefer_local_infra,
        )
        self.enable_llm_generation = enable_llm_generation and bool(self.settings.llm_api_key)
        self._llm = None
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _get_llm(self) -> Any | None:
        if not self.enable_llm_generation:
            return None
        if self._llm is None:
            from langchain_openai import ChatOpenAI

            self._llm = ChatOpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                model=self.settings.llm_model,
                temperature=0.2,
                timeout=self.settings.llm_timeout_sec,
            )
        return self._llm

    async def _synthesize_with_optional_llm(
        self,
        *,
        agent_name: str,
        skill_prompt: str,
        memory_text: str,
        query: str,
        chunks: list[RetrievedChunk],
        fallback_text: str,
        authoritative_facts: str = "",
    ) -> str:
        llm = self._get_llm()
        if llm is None:
            return fallback_text

        evidence = "\n\n".join(
            f"[{i}] 《{c.title}》(doc_id={c.doc_id}, year={c.year})\n{c.content}"
            for i, c in enumerate(chunks, start=1)
        )
        facts_block = (
            f"\n\n【权威系统事实（必须严格遵守，不得改写或编造不同值）】\n{authoritative_facts}"
            if authoritative_facts
            else ""
        )
        system_content = (
            f"你是 DocuPilot 下的专业子智能体 `{agent_name}`。\n"
            f"{skill_prompt}\n\n"
            f"请严格依据检索证据和记忆上下文作答，禁止编造未提供的规定。"
            f"{facts_block}"
        )
        user_content = (
            f"用户问题：{query}\n\n"
            f"记忆上下文：\n{memory_text or '无'}\n\n"
            f"知识库证据：\n{evidence or '无匹配文档'}"
        )
        try:
            resp = await llm.ainvoke(
                [SystemMessage(content=system_content), HumanMessage(content=user_content)]
            )
            text = str(resp.content).strip()
            return text or fallback_text
        except Exception:
            return fallback_text

    async def _run_single_subagent(
        self,
        *,
        intent: IntentType,
        role: str,
        query: str,
        entities: dict[str, str],
        mem_ctx: MemoryContext,
        focus_hint: str = "",
    ) -> SubAgentOutput:
        agent_name = INTENT_TO_AGENT[intent]
        skill_names, skill_prompt = self.skills.render_prompt_injection(agent_name, query)
        if focus_hint:
            skill_prompt = f"{skill_prompt}\n\n{focus_hint}"
        mem_text = mem_ctx.to_prompt_text()

        # 1. 人工客服转接队列
        if intent == IntentType.HUMAN_HANDOFF:
            ticket_id = f"ESC-{uuid.uuid4().hex[:6].upper()}"
            answer = (
                f"已为您转接人工客服专员处理（排队单号：`{ticket_id}`），"
                f"当前会话上下文与历史记录已同步推送至值班坐席，请保持畅通。"
            )
            return SubAgentOutput(
                agent_name=agent_name,
                intent=intent.value,
                role=role,
                activated_skills=skill_names,
                answer_section=answer,
                ticket_info={"ticket_id": ticket_id, "type": "human_handoff", "priority": "HIGH"},
                escalated=True,
            )

        # 2. 跨文档对比分析子智能体
        if intent == IntentType.MULTI_DOC_COMPARE:
            chunks = self.rag.retrieve(query, top_k=4, enable_multi_query=True, enable_bm25=True, enable_rerank=True)
            citations = [{"doc_id": c.doc_id, "title": c.title, "year": c.year} for c in chunks[:3]]
            bullet_lines = [f"- **《{c.title}》({c.year})**：{c.content}" for c in chunks[:3]]
            fallback = "### 多文档政策对比结论\n" + "\n".join(bullet_lines)
            if mem_ctx.user_profile.get("degree_track"):
                fallback += f"\n\n> 结合您的画像（{mem_ctx.user_profile['degree_track']}），建议重点关注对应培养类别的条款差异。"

            answer = await self._synthesize_with_optional_llm(
                agent_name=agent_name,
                skill_prompt=skill_prompt,
                memory_text=mem_text,
                query=query,
                chunks=chunks[:3],
                fallback_text=fallback,
            )
            return SubAgentOutput(
                agent_name=agent_name,
                intent=intent.value,
                role=role,
                activated_skills=skill_names,
                answer_section=answer,
                citations=citations,
            )

        # 3. 业务办理与工单提交子智能体
        if intent == IntentType.SERVICE_TICKET:
            chunks = self.rag.retrieve(query, top_k=3, enable_multi_query=True, enable_bm25=True, enable_rerank=True)
            top_sop = chunks[0] if chunks else None
            ticket_id = f"TK-{uuid.uuid4().hex[:6].upper()}"
            topic = entities.get("domain_topic", "综合业务办理")
            location = entities.get("location") or mem_ctx.user_profile.get("location_hint", "待补充")

            ticket_info = {
                "ticket_id": ticket_id,
                "category": topic,
                "location": location,
                "priority": "NORMAL",
                "status": "SUBMITTED",
            }
            sop_hint = f"\n- **办理规范依据（《{top_sop.title}》）**：{top_sop.content}" if top_sop else ""
            fallback = (
                f"### 业务工单已受理\n"
                f"- **工单编号**：`{ticket_id}`（类别：{topic}｜地点/对象：{location}｜状态：已提交待审核）"
                f"{sop_hint}"
            )
            answer = await self._synthesize_with_optional_llm(
                agent_name=agent_name,
                skill_prompt=skill_prompt,
                memory_text=mem_text,
                query=query,
                chunks=chunks[:2],
                fallback_text=fallback,
                authoritative_facts=(
                    f"工单编号={ticket_id}；类别={topic}；地点/对象={location}；"
                    f"优先级=NORMAL（普通，非加急）；状态=SUBMITTED（已提交待审核，无需用户再次提交）。"
                    f"请直接确认该工单已受理并给出编号，不得声称『补充信息后正式提交』，不得改写为加急/P1/P0。"
                ),
            )
            citations = [{"doc_id": c.doc_id, "title": c.title, "year": c.year} for c in chunks[:2]]
            return SubAgentOutput(
                agent_name=agent_name,
                intent=intent.value,
                role=role,
                activated_skills=skill_names,
                answer_section=answer,
                citations=citations,
                ticket_info=ticket_info,
            )

        # 4. 紧急投诉与故障排查子智能体
        if intent == IntentType.COMPLAINT_URGENT:
            chunks = self.rag.retrieve(query, top_k=3, enable_multi_query=True, enable_bm25=True, enable_rerank=True)
            ticket_id = f"EMG-{uuid.uuid4().hex[:6].upper()}"
            priority = "P0" if any(k in query for k in ("断网", "崩溃", "漏水", "502")) else "P1"
            ticket_info = {
                "ticket_id": ticket_id,
                "category": "urgent_complaint",
                "priority": priority,
                "status": "ESCALATED",
            }
            top_sop = chunks[0] if chunks else None
            sop_text = f"\n- **应急处置指引（《{top_sop.title}》）**：{top_sop.content}" if top_sop else ""
            fallback = (
                f"非常抱歉给您带来不便！系统已为您自动创建 **{priority} 加急工单**（编号：`{ticket_id}`）并推送至值班负责人优先核查。"
                f"{sop_text}"
            )
            answer = await self._synthesize_with_optional_llm(
                agent_name=agent_name,
                skill_prompt=skill_prompt,
                memory_text=mem_text,
                query=query,
                chunks=chunks[:2],
                fallback_text=fallback,
                authoritative_facts=(
                    f"工单编号={ticket_id}；定级={priority}（已定级，请勿改写为其他级别）；"
                    f"状态=ESCALATED（已升级至值班负责人）。正文须与该定级保持一致，"
                    f"并直接给出该工单编号与升级状态，不得表示『无法预生成编号』。"
                ),
            )
            citations = [{"doc_id": c.doc_id, "title": c.title, "year": c.year} for c in chunks[:2]]
            return SubAgentOutput(
                agent_name=agent_name,
                intent=intent.value,
                role=role,
                activated_skills=skill_names,
                answer_section=answer,
                citations=citations,
                ticket_info=ticket_info,
                escalated=True,
            )

        # 5. 默认政策知识库问答子智能体 (POLICY_QA)
        chunks = self.rag.retrieve(query, top_k=3, enable_multi_query=True, enable_bm25=True, enable_rerank=True)
        citations = [{"doc_id": c.doc_id, "title": c.title, "year": c.year} for c in chunks[:2]]
        if chunks:
            primary_doc = chunks[0]
            fallback = f"依据 **《{primary_doc.title}》**：{primary_doc.content}"
            if len(chunks) > 1 and chunks[1].rerank_score >= 0.45:
                fallback += f"\n\n补充参考 **《{chunks[1].title}》**：{chunks[1].content}"
        else:
            fallback = "暂未在知识库中检索到完全匹配的政策条款，建议补充关键词或转接人工专员进一步核实。"

        answer = await self._synthesize_with_optional_llm(
            agent_name=agent_name,
            skill_prompt=skill_prompt,
            memory_text=mem_text,
            query=query,
            chunks=chunks[:2],
            fallback_text=fallback,
        )
        return SubAgentOutput(
            agent_name=agent_name,
            intent=intent.value,
            role=role,
            activated_skills=skill_names,
            answer_section=answer,
            citations=citations,
        )

    def _build_graph(self):
        async def route_and_recall_node(state: OrchestratorState) -> dict[str, Any]:
            query = state["query"]
            decision = self.router.route(query)
            mem_ctx = await self.memory.arecall_context(
                user_id=state["user_id"],
                session_id=state["session_id"],
                query=query,
            )
            trace = list(state.get("trace_steps", []))
            trace.append(
                f"router:{decision.primary_intent.value}(compound={decision.is_compound},conf={decision.confidence:.2f})"
            )
            trace.append(
                f"memory:wm={len(mem_ctx.working_messages)},ep={len(mem_ctx.episodic_memories)},prof={len(mem_ctx.user_profile)}"
            )
            return {
                "intent_decision": decision.model_dump(mode="json"),
                "memory_context": mem_ctx.model_dump(mode="json"),
                "trace_steps": trace,
            }

        async def dispatch_agents_node(state: OrchestratorState) -> dict[str, Any]:
            decision = IntentDecision(**state["intent_decision"])
            mem_ctx = MemoryContext(**state["memory_context"])
            query = state["query"]

            # 组装主 Agent +（复合问题时的）辅 Agent 并行协程任务
            coros = [
                self._run_single_subagent(
                    intent=decision.primary_intent,
                    role="primary",
                    query=query,
                    entities=decision.extracted_entities,
                    mem_ctx=mem_ctx,
                    focus_hint=(
                        "【复合查询分工】用户请求包含多个子任务，你只负责其中属于"
                        f"『{decision.primary_intent.value}』的部分，不要重复完成其他子任务，"
                        "其余子任务由并行子智能体分别处理。"
                        if decision.is_compound
                        else ""
                    ),
                )
            ]
            if decision.is_compound:
                for sec_intent in decision.secondary_intents:
                    coros.append(
                        self._run_single_subagent(
                            intent=sec_intent,
                            role="secondary",
                            query=query,
                            entities=decision.extracted_entities,
                            mem_ctx=mem_ctx,
                            focus_hint=(
                                "【复合查询分工】用户请求包含多个子任务，你只负责其中属于"
                                f"『{sec_intent.value}』的部分，不要重复完成其他子任务，"
                                "其余子任务由并行子智能体分别处理。"
                            ),
                        )
                    )

            outputs: list[SubAgentOutput] = await asyncio.gather(*coros)
            trace = list(state.get("trace_steps", []))
            dispatched = [f"{o.role}:{o.agent_name}" for o in outputs]
            trace.append(f"dispatched:[{','.join(dispatched)}]")

            return {
                "subagent_outputs": [o.model_dump(mode="json") for o in outputs],
                "trace_steps": trace,
            }

        async def merge_and_persist_node(state: OrchestratorState) -> dict[str, Any]:
            decision = IntentDecision(**state["intent_decision"])
            outputs = [SubAgentOutput(**o) for o in state.get("subagent_outputs", [])]

            # 1. 合并主辅回复文本、去重引用与激活技能
            sections = [o.answer_section for o in outputs if o.answer_section]
            final_answer = "\n\n---\n\n".join(sections) if len(sections) > 1 else (sections[0] if sections else "")

            seen_docs: set[str] = set()
            merged_citations: list[dict[str, str]] = []
            merged_skills: list[str] = []
            ticket_info: dict[str, Any] | None = None
            escalated = False

            for o in outputs:
                for sk in o.activated_skills:
                    if sk not in merged_skills:
                        merged_skills.append(sk)
                for cit in o.citations:
                    if cit["doc_id"] not in seen_docs:
                        seen_docs.add(cit["doc_id"])
                        merged_citations.append(cit)
                if o.ticket_info is not None:
                    ticket_info = o.ticket_info
                if o.escalated:
                    escalated = True

            # 2. 异步回写三级记忆（Redis 工作记忆/画像 + 线程池 Qdrant 情景记忆）
            await self.memory.apersist_turn(
                user_id=state["user_id"],
                session_id=state["session_id"],
                query=state["query"],
                answer=final_answer,
                intent=decision.primary_intent.value,
                entities=decision.extracted_entities,
            )

            trace = list(state.get("trace_steps", []))
            trace.append(f"merged:citations={len(merged_citations)},skills={len(merged_skills)}")

            return {
                "final_answer": final_answer,
                "citations": merged_citations,
                "activated_skills": merged_skills,
                "ticket_info": ticket_info,
                "escalated": escalated,
                "trace_steps": trace,
            }

        builder = StateGraph(OrchestratorState)
        builder.add_node("route_and_recall", route_and_recall_node)
        builder.add_node("dispatch_agents", dispatch_agents_node)
        builder.add_node("merge_and_persist", merge_and_persist_node)

        builder.add_edge(START, "route_and_recall")
        builder.add_edge("route_and_recall", "dispatch_agents")
        builder.add_edge("dispatch_agents", "merge_and_persist")
        builder.add_edge("merge_and_persist", END)

        return builder.compile(checkpointer=self.checkpointer)

    async def ainvoke(
        self,
        *,
        user_id: str,
        session_id: str,
        query: str,
    ) -> dict[str, Any]:
        """异步执行完整多智能体问答链路。"""
        return await self.graph.ainvoke(
            {
                "user_id": user_id,
                "session_id": session_id,
                "query": query,
                "trace_steps": [],
            },
            config={"configurable": {"thread_id": session_id}},
        )