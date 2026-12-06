from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """智能问答与业务办理请求。"""

    user_id: str = Field(..., min_length=1, examples=["stu_202601"])
    session_id: str = Field(..., min_length=1, examples=["sess_001"])
    query: str = Field(..., min_length=1, max_length=2000, examples=["对比2025和2026版专硕培养方案区别"])


class CitationItem(BaseModel):
    doc_id: str
    title: str
    year: str


class ChatResponse(BaseModel):
    """结构化对话响应：包含路由决策、引用溯源、工单状态、激活技能与链路耗时。"""

    user_id: str
    session_id: str
    primary_intent: str
    is_compound: bool
    confidence: float
    dispatched_agents: list[str]
    activated_skills: list[str]
    answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    ticket_info: dict[str, Any] | None = None
    escalated: bool = False
    latency_ms: float
    trace_steps: list[str] = Field(default_factory=list)


class DocumentIngestItem(BaseModel):
    doc_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    category: str = Field(default="general")
    year: str = Field(default="2026")
    content: str = Field(..., min_length=1)


class IngestRequest(BaseModel):
    documents: list[DocumentIngestItem] = Field(..., min_length=1)


class IngestResponse(BaseModel):
    added_or_updated: int
    total_documents: int
    qdrant_mode: str


class MemoryInspectResponse(BaseModel):
    user_id: str
    session_id: str | None = None
    user_profile: dict[str, str]
    working_messages: list[dict[str, str]]
    redis_mode: str
    qdrant_mode: str