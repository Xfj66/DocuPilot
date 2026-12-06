import asyncio

from src.agents.orchestrator import DocuPilotOrchestrator
from src.memory.layered_memory import LayeredMemoryManager
from src.skills.loader import DynamicSkillLoader


def test_dynamic_skill_loader_supports_markdown_and_json():
    """验证支持从 Markdown 与 JSON 加载规范，并按 Agent 与关键词动态注入。"""
    loader = DynamicSkillLoader()
    assert len(loader.all_skills) >= 4

    names_qa, prompt_qa = loader.render_prompt_injection(
        "knowledge_qa_agent", "国奖申请绩点要求是多少？"
    )
    assert "policy_qa_grounded" in names_qa
    assert "引用来源" in prompt_qa

    names_emg, prompt_emg = loader.render_prompt_injection(
        "emergency_triage_agent", "食堂窗口多扣费了请加急处理"
    )
    assert "emergency_triage_protocol" in names_emg
    assert "P0/P1" in prompt_emg


def test_layered_memory_persists_working_profile_and_episodic_across_sessions():
    """验证 L1 工作记忆、L3 用户画像与 L2 跨会话 Qdrant 情景记忆（线程池）完整生效。"""

    async def _run():
        mgr = LayeredMemoryManager(prefer_local_fallback=True)
        # 会话 1：用户透露专硕身份与宿舍楼栋
        await mgr.apersist_turn(
            user_id="stu_001",
            session_id="sess_1",
            query="我是研一专硕，住在东区3栋，想问下2026版培养方案实习时长要求",
            answer="2026版专硕实践时长为8个月。",
            intent="policy_qa",
            entities={"location": "3栋", "domain_topic": "培养方案"},
        )

        # 会话 2（新 session_id，同 user_id）：应召回历史情景记忆与用户画像
        ctx = await mgr.arecall_context(
            user_id="stu_001",
            session_id="sess_2",
            query="之前问过的专硕培养方案实践时长是多少来着？",
        )
        assert ctx.user_profile.get("degree_track") == "专业学位硕士（专硕）"
        assert ctx.user_profile.get("grade") == "研一"
        assert len(ctx.episodic_memories) >= 1
        assert "8个月" in ctx.episodic_memories[0]

        # 回到会话 1：工作记忆保留上轮问答
        wm_1 = await mgr.aget_working_memory("sess_1")
        assert len(wm_1) == 2

    asyncio.run(_run())


def test_orchestrator_compound_parallel_multi_agent_and_memory_injection():
    """验证复合问题触发主辅 Agent 并行执行、动态技能注入及结果合并。"""

    async def _run():
        orch = DocuPilotOrchestrator(prefer_local_infra=True)

        # 第一轮先沉淀用户画像（专硕）
        await orch.ainvoke(
            user_id="stu_002",
            session_id="sess_a",
            query="我是专硕新生，请问一等学业奖学金标准是什么？",
        )

        # 第二轮复合问题：同时包含“对比”与“提交申请”
        res = await orch.ainvoke(
            user_id="stu_002",
            session_id="sess_a",
            query="帮我对比一等和二等学业奖学金的区别，顺便提交一份奖学金申请",
        )

        assert res["intent_decision"]["is_compound"] is True
        dispatched_agents = {o["agent_name"] for o in res["subagent_outputs"]}
        assert dispatched_agents >= {"comparison_analyst_agent", "ticket_action_agent"}
        assert res["ticket_info"] is not None
        assert res["ticket_info"]["ticket_id"].startswith("TK-")
        assert "multi_doc_comparison" in res["activated_skills"]
        assert "ticket_action_guard" in res["activated_skills"]
        assert "专业学位硕士（专硕）" in res["final_answer"]
        assert len(res["citations"]) >= 1

    asyncio.run(_run())


def test_orchestrator_emergency_and_human_handoff():
    """验证紧急故障触发 P0/P1 加急升级与转人工队列。"""

    async def _run():
        orch = DocuPilotOrchestrator(prefer_local_infra=True)

        res_emg = await orch.ainvoke(
            user_id="stu_003",
            session_id="sess_emg",
            query="实验室突然断网训练中断了，系统报错请加急排查！",
        )
        assert res_emg["escalated"] is True
        assert res_emg["ticket_info"]["priority"] == "P0"

        res_human = await orch.ainvoke(
            user_id="stu_003",
            session_id="sess_human",
            query="请直接帮我转人工客服处理",
        )
        assert res_human["escalated"] is True
        assert res_human["ticket_info"]["ticket_id"].startswith("ESC-")

    asyncio.run(_run())