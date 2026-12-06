import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from evals.eval_e2e_judge import run_e2e_evaluation
from src.api.app import create_app


def test_fastapi_chat_memory_kb_ingest_and_sse_stream():
    """验证 FastAPI 全量端点：探活、同步对话、记忆查询、热追加知识库、SSE 流式输出与技能热重载。"""
    app = create_app(prefer_local_infra=True)

    with TestClient(app) as client:
        # 1. 健康检查
        health = client.get("/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["kb_documents"] >= 20
        assert "policy_qa_grounded" in h_data["loaded_skills"]

        # 2. 标准异步对话（含用户画像写入）
        chat_resp = client.post(
            "/api/v1/chat",
            json={
                "user_id": "api_stu_01",
                "session_id": "api_sess_01",
                "query": "我是研二学硕，请问2026年国家奖学金申请绩点要求是多少？",
            },
        )
        assert chat_resp.status_code == 200
        c_data = chat_resp.json()
        assert c_data["primary_intent"] == "policy_qa"
        assert "15%" in c_data["answer"]
        assert len(c_data["citations"]) >= 1
        assert c_data["latency_ms"] >= 0

        # 3. 记忆状态检查：确认用户画像与会话工作记忆已落库
        mem_resp = client.get(
            "/api/v1/memory/api_stu_01",
            params={"session_id": "api_sess_01"},
        )
        assert mem_resp.status_code == 200
        m_data = mem_resp.json()
        assert m_data["user_profile"].get("degree_track") == "学术学位硕士（学硕）"
        assert len(m_data["working_messages"]) == 2

        # 4. 知识库文档热追加并立即召回
        ingest_resp = client.post(
            "/api/v1/kb/ingest",
            json={
                "documents": [
                    {
                        "doc_id": "pol_gpu_cluster_2026",
                        "title": "2026年人工智能学院GPU算力集群申请办法",
                        "category": "academic",
                        "year": "2026",
                        "content": "每位硕士生默认分配200卡时A100免费额度，单次任务最长运行72小时，需提交导师签字申请。",
                    }
                ]
            },
        )
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["added_or_updated"] == 1

        new_q = client.post(
            "/api/v1/chat",
            json={
                "user_id": "api_stu_01",
                "session_id": "api_sess_01",
                "query": "学院GPU算力集群每位硕士生免费分配多少卡时？",
            },
        )
        assert new_q.status_code == 200
        assert "200卡时" in new_q.json()["answer"]

        # 5. SSE 流式接口验证
        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={
                "user_id": "api_stu_01",
                "session_id": "api_sess_02",
                "query": "对比一等和二等学业奖学金的区别，并顺便帮我提交申请",
            },
        ) as sse_resp:
            assert sse_resp.status_code == 200
            raw_stream = "".join(sse_resp.iter_text())
            assert "event: route" in raw_stream
            assert "event: token" in raw_stream
            assert "event: metadata" in raw_stream
            assert "event: done" in raw_stream

        # 6. 动态技能热重载
        reload_resp = client.post("/api/v1/skills/reload")
        assert reload_resp.status_code == 200
        assert reload_resp.json()["reloaded_count"] >= 4


def test_e2e_judge_evaluation_passes_regression_gate(tmp_path: Path):
    """验证 15 条端到端业务基准全部通过四维评分回归门控。"""
    report = asyncio.run(
        run_e2e_evaluation(
            use_llm_judge=False,
            regression_min_score=4.2,
            save_report_path=tmp_path / "e2e_report.json",
        )
    )
    assert report["regression_passed"] is True
    assert report["intent_accuracy_pct"] >= 90.0
    assert report["avg_overall"] >= 4.2
    assert (tmp_path / "e2e_report.json").exists()