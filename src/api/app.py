import asyncio
import json
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse

from src.agents.orchestrator import DocuPilotOrchestrator
from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    CitationItem,
    IngestRequest,
    IngestResponse,
    MemoryInspectResponse,
)
from src.core.config import Settings, get_settings


def _sse_pack(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    *,
    settings: Settings | None = None,
    orchestrator: DocuPilotOrchestrator | None = None,
    prefer_local_infra: bool = False,
) -> FastAPI:
    """FastAPI 应用工厂：支持生产环境自动连接 Docker 设施，也支持单测注入离线实例。"""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if orchestrator is not None:
            app_instance.state.orchestrator = orchestrator
        else:
            app_instance.state.orchestrator = DocuPilotOrchestrator(
                settings=cfg,
                enable_llm_generation=bool(cfg.llm_api_key),
                prefer_local_infra=prefer_local_infra,
            )
        yield

    app_instance = FastAPI(
        title="DocuPilot Multi-Agent Knowledge Assistant API",
        version="0.1.0",
        description="基于 LangGraph、混合 RAG、动态 Skills 与三级异步记忆的企业/高校智能问答服务",
        lifespan=lifespan,
    )

    def _get_orch() -> DocuPilotOrchestrator:
        orch = getattr(app_instance.state, "orchestrator", None)
        if orch is None:
            raise HTTPException(status_code=503, detail="Orchestrator 尚未初始化")
        return orch

    @app_instance.get("/health")
    async def health_check() -> dict:
        orch = _get_orch()
        return {
            "status": "ok",
            "app": cfg.app_name,
            "env": cfg.app_env,
            "llm_generation_enabled": orch.enable_llm_generation,
            "qdrant_mode": orch.rag.qdrant_mode,
            "redis_mode": orch.memory.redis_mode,
            "kb_documents": len(orch.rag._docs),
            "loaded_skills": [s.name for s in orch.skills.all_skills],
        }

    @app_instance.post("/api/v1/chat", response_model=ChatResponse)
    async def chat_endpoint(req: ChatRequest) -> ChatResponse:
        orch = _get_orch()
        t0 = time.perf_counter()
        result = await orch.ainvoke(
            user_id=req.user_id,
            session_id=req.session_id,
            query=req.query,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        decision = result["intent_decision"]
        dispatched = [o["agent_name"] for o in result.get("subagent_outputs", [])]

        return ChatResponse(
            user_id=req.user_id,
            session_id=req.session_id,
            primary_intent=decision["primary_intent"],
            is_compound=decision["is_compound"],
            confidence=decision["confidence"],
            dispatched_agents=dispatched,
            activated_skills=result.get("activated_skills", []),
            answer=result.get("final_answer", ""),
            citations=[CitationItem(**c) for c in result.get("citations", [])],
            ticket_info=result.get("ticket_info"),
            escalated=bool(result.get("escalated", False)),
            latency_ms=latency_ms,
            trace_steps=result.get("trace_steps", []),
        )

    @app_instance.post("/api/v1/chat/stream")
    async def chat_stream_endpoint(req: ChatRequest) -> StreamingResponse:
        """SSE 流式对话端点：先下发路由与记忆状态，再流式输出回复正文与溯源元数据。"""
        orch = _get_orch()

        async def event_generator() -> AsyncGenerator[str, None]:
            t0 = time.perf_counter()
            result = await orch.ainvoke(
                user_id=req.user_id,
                session_id=req.session_id,
                query=req.query,
            )
            decision = result["intent_decision"]
            yield _sse_pack(
                "route",
                {
                    "primary_intent": decision["primary_intent"],
                    "is_compound": decision["is_compound"],
                    "confidence": decision["confidence"],
                    "dispatched_agents": [
                        o["agent_name"] for o in result.get("subagent_outputs", [])
                    ],
                },
            )

            answer = result.get("final_answer", "")
            chunk_size = 24
            for i in range(0, len(answer), chunk_size):
                yield _sse_pack("token", {"delta": answer[i : i + chunk_size]})
                await asyncio.sleep(0)

            yield _sse_pack(
                "metadata",
                {
                    "activated_skills": result.get("activated_skills", []),
                    "citations": result.get("citations", []),
                    "ticket_info": result.get("ticket_info"),
                    "escalated": bool(result.get("escalated", False)),
                },
            )
            yield _sse_pack(
                "done",
                {"latency_ms": round((time.perf_counter() - t0) * 1000, 2)},
            )

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app_instance.post("/api/v1/kb/ingest", response_model=IngestResponse)
    async def ingest_kb_endpoint(req: IngestRequest) -> IngestResponse:
        """热追加新文档到混合知识库（自动保留原有文档并按内容哈希去重）。"""
        orch = _get_orch()
        before_count = len(orch.rag._docs)
        merged_docs = [*orch.rag._docs, *[d.model_dump() for d in req.documents]]
        total_after = orch.rag.ingest_documents(merged_docs)
        return IngestResponse(
            added_or_updated=max(0, total_after - before_count),
            total_documents=total_after,
            qdrant_mode=orch.rag.qdrant_mode,
        )

    @app_instance.get("/api/v1/memory/{user_id}", response_model=MemoryInspectResponse)
    async def inspect_memory_endpoint(
        user_id: str,
        session_id: str | None = Query(default=None),
    ) -> MemoryInspectResponse:
        """查询用户画像与指定会话的工作记忆状态。"""
        orch = _get_orch()
        profile = await orch.memory.aget_user_profile(user_id)
        working = (
            await orch.memory.aget_working_memory(session_id) if session_id else []
        )
        return MemoryInspectResponse(
            user_id=user_id,
            session_id=session_id,
            user_profile=profile,
            working_messages=working,
            redis_mode=orch.memory.redis_mode,
            qdrant_mode=orch.memory.qdrant_mode,
        )

    @app_instance.post("/api/v1/skills/reload")
    async def reload_skills_endpoint() -> dict:
        """热重载 skills/ 目录下的业务规范文件。"""
        orch = _get_orch()
        count = orch.skills.reload()
        return {
            "reloaded_count": count,
            "skills": [s.name for s in orch.skills.all_skills],
        }

    return app_instance


app = create_app()