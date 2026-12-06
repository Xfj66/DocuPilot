# DocuPilot

**Enterprise & Campus Multi-Source Knowledge Base QA Agent Assistant**

DocuPilot is a multi-source knowledge base assistant for enterprise and campus scenarios. It chains **intent routing → hybrid retrieval → multi-agent orchestration → layered memory → dynamic skills** into a single explainable, evaluable end-to-end pipeline. It answers policy questions and also handles service tickets, cross-document comparison, urgent complaint escalation, and human hand-off.

---

## Core Capabilities

| Capability | Description |
| :--- | :--- |
| **Three-way weighted intent routing** | Rule matching + semantic prototypes + LLM fallback fused into one decision, with compound-intent detection and parallel primary/secondary agent dispatch |
| **Hybrid RAG retrieval** | Qdrant dense vectors + BM25 sparse retrieval + RRF fusion + multi-query rewriting + domain-aware reranking |
| **Multi-agent orchestration** | LangGraph StateGraph dispatches to policy-QA / comparison / ticket / emergency / human-handoff sub-agents by intent |
| **Three-tier layered memory** | L1 Redis working memory / L2 Qdrant episodic memory / L3 Redis user profile, with cross-session recall |
| **Dynamic skill injection** | Markdown (Frontmatter) and JSON skill files matched and injected at runtime by agent + keyword |
| **Evaluable closed loop** | Offline intent, retrieval, and end-to-end four-dimension (LLM-as-a-Judge) evaluations with regression gating |

---

## Architecture Overview

```
User request
   │
   ▼
[Three-way weighted intent router]  rules 0.35 + semantic 0.30 + llm 0.35
   │  (compound intent → parallel primary + secondary agents)
   ▼
[route_and_recall]  concurrently recall three-tier memory (working / episodic / profile)
   │
   ▼
[dispatch_agents]  asyncio.gather parallel sub-agent dispatch
   │    ├─ knowledge_qa_agent       policy knowledge-base QA
   │    ├─ comparison_analyst_agent cross-document comparison
   │    ├─ ticket_action_agent      service ticket handling
   │    ├─ emergency_triage_agent   urgent complaint & incident escalation
   │    └─ human_escalation_queue   human agent hand-off
   │   (retrieval via Hybrid RAG + dynamic skill prompt injection + optional LLM synthesis)
   ▼
[merge_and_persist]  merge citations/skills/tickets → async write-back to three-tier memory
   │
   ▼
Structured response + SSE streaming
```

---

## Tech Stack

- **Frameworks**: FastAPI · LangGraph · LangChain
- **Storage**: Qdrant (vectors) · Redis (working memory / profile) · BM25 (sparse retrieval)
- **Models**: Any OpenAI-compatible endpoint (DeepSeek / Qwen / OpenAI, including third-party relays)
- **Engineering**: Pydantic Settings · Pytest · Docker Compose

---

## Quick Start

### 1. Install dependencies

```bash
pip install -e .
# or with uv
uv sync
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and fill in your LLM endpoint:

```ini
APP_ENV=dev
LLM_API_KEY=sk-your-key
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat

REDIS_URL=redis://localhost:6379/0
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=docupilot_kb
```

> Without `LLM_API_KEY`, the system automatically degrades to offline deterministic answers; all tests and evaluations run at zero cost.

### 3. Start infrastructure (optional)

```bash
docker compose up -d redis qdrant
```

> Without Docker, Qdrant falls back to in-memory mode and Redis falls back to local memory; functionality is not blocked.

### 4. Start the service

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

Or bring up the full stack with Docker Compose:

```bash
docker compose up --build
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check (LLM/storage mode, KB size, loaded skills) |
| `POST` | `/api/v1/chat` | Synchronous QA and service handling |
| `POST` | `/api/v1/chat/stream` | SSE streaming QA (`route` / `token` / `metadata` / `done`) |
| `POST` | `/api/v1/kb/ingest` | Incremental knowledge-base ingest (hash dedup) |
| `GET` | `/api/v1/memory/{user_id}` | Inspect user profile and working memory |
| `POST` | `/api/v1/skills/reload` | Hot-reload skill files |

Example:

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"stu_01","session_id":"s1","query":"How much is the national scholarship for master students per year, and what is the GPA requirement?"}'
```

---

## Evaluation

Three offline evaluation suites are built in, producing a unified summary report:

```bash
python -m evals.eval_intent        # intent: rule / semantic / fused comparison
python -m evals.eval_rag           # hybrid RAG: Recall@5 / MRR@5 / Hit@5
python -m evals.eval_e2e_judge     # end-to-end four-dimension (deterministic judge)
python -m evals.run_all_evals --llm-judge   # one-click full suite + LLM-as-a-Judge
```

Reference results (real LLM judge):

| Module | Metric | Result |
| :--- | :--- | :---: |
| Intent | Three-way fused accuracy | 100.00% |
| Hybrid RAG | Full RAG Recall@5 / MRR@5 / Hit@5 | 100% / 100% / 100% |
| End-to-end | Intent routing accuracy | 100.00% |
| End-to-end | Relevance / Accuracy / Completeness / Usefulness | 5.00 / 4.80 / 4.67 / 4.93 |
| End-to-end | Overall score (regression gate) | 4.85 / 5.0 PASS |

---

## Repository Layout

```
docupilot/
├── src/
│   ├── core/          # Global configuration (Pydantic Settings)
│   ├── router/        # Three-way weighted intent router
│   ├── rag/           # Hybrid retrieval + local feature-hashing vectors + seed KB
│   ├── memory/        # Three-tier layered memory (Redis / Qdrant)
│   ├── skills/        # Dynamic skill loader
│   ├── agents/        # LangGraph multi-agent orchestrator
│   └── api/           # FastAPI app and data models
├── skills/            # Skill definitions (Markdown / JSON)
├── evals/             # Intent / retrieval / end-to-end evaluation
├── tests/             # Unit tests (forced offline deterministic run)
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

---

## Testing

```bash
pytest -q
```

Tests are forced offline in `tests/conftest.py` and never issue real LLM requests, keeping runs fast, reproducible, and zero-cost.

---

## License

MIT
