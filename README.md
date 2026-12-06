# DocuPilot

**企业 / 高校多源知识库问答 Agent 助手**

DocuPilot 是一个面向企业与高校场景的多源知识库智能问答与业务办理助手。它把「意图路由 → 混合检索 → 多智能体编排 → 分层记忆 → 动态技能」串成一条可解释、可评测的端到端链路：既能回答政策条款类问题，也能完成工单办理、跨文档对比、紧急投诉升级与人工转接。

---

## 核心能力

| 能力 | 说明 |
| :--- | :--- |
| **三路加权意图路由** | 规则匹配 + 语义原型 + LLM 兜底三路融合，支持复合意图识别与主辅 Agent 并行调度 |
| **混合 RAG 检索** | Qdrant 稠密向量 + BM25 稀疏检索 + RRF 融合 + 多查询改写 + 领域重排 |
| **多智能体编排** | 基于 LangGraph StateGraph，按意图分发至政策问答 / 对比分析 / 工单 / 应急 / 人工转接子智能体 |
| **三级分层记忆** | L1 Redis 工作记忆 / L2 Qdrant 情景记忆 / L3 Redis 用户画像，跨会话召回 |
| **动态 Skills 注入** | Markdown（Frontmatter）与 JSON 技能文件按 Agent + 关键词运行时匹配注入 |
| **可评测闭环** | 意图、检索、端到端四维（LLM-as-a-Judge）三套离线评测，支持回归门控 |

---

## 架构总览

```
用户请求
   │
   ▼
[三路加权意图路由器]  rules 0.35 + semantic 0.30 + llm 0.35
   │  （复合意图 → 主 + 辅 Agent 并行）
   ▼
[route_and_recall]  并发召回三级记忆（工作记忆 / 情景记忆 / 用户画像）
   │
   ▼
[dispatch_agents]  asyncio.gather 并行调度子智能体
   │    ├─ knowledge_qa_agent       政策知识库问答
   │    ├─ comparison_analyst_agent 跨文档对比分析
   │    ├─ ticket_action_agent      业务工单办理
   │    ├─ emergency_triage_agent   紧急投诉与故障升级
   │    └─ human_escalation_queue   人工客服转接
   │   （检索走 Hybrid RAG + 动态 Skills 提示注入 + 可选 LLM 合成）
   ▼
[merge_and_persist]  合并引用/技能/工单 → 异步回写三级记忆
   │
   ▼
结构化响应 + SSE 流式输出
```

---

## 技术栈

- **框架**：FastAPI · LangGraph · LangChain
- **存储**：Qdrant（向量）· Redis（工作记忆/画像）· BM25（稀疏检索）
- **模型**：任意 OpenAI 兼容接口（DeepSeek / Qwen / OpenAI，含第三方中转）
- **工程**：Pydantic Settings · Pytest · Docker Compose

---

## 快速开始

### 1. 安装依赖

```bash
pip install -e .
# 或使用 uv
uv sync
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，填入大模型接口信息：

```ini
APP_ENV=dev
LLM_API_KEY=sk-your-key
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat

REDIS_URL=redis://localhost:6379/0
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=docupilot_kb
```

> 未配置 `LLM_API_KEY` 时系统自动降级为离线确定性回答，所有测试与评测均可零成本运行。

### 3. 启动基础设施（可选）

```bash
docker compose up -d redis qdrant
```

> 无 Docker 时，Qdrant 自动回退内存模式、Redis 自动回退本地内存，功能不受阻断。

### 4. 启动服务

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

或使用 Docker Compose 一键启动全栈：

```bash
docker compose up --build
```

---

## API 接口

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/health` | 健康检查（LLM/存储模式、知识库规模、已加载技能） |
| `POST` | `/api/v1/chat` | 同步问答与业务办理 |
| `POST` | `/api/v1/chat/stream` | SSE 流式问答（`route` / `token` / `metadata` / `done`） |
| `POST` | `/api/v1/kb/ingest` | 知识库增量入库（哈希去重） |
| `GET` | `/api/v1/memory/{user_id}` | 查看用户画像与工作记忆 |
| `POST` | `/api/v1/skills/reload` | 热重载技能文件 |

示例：

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"stu_01","session_id":"s1","query":"国家奖学金硕士每年多少钱，绩点要求是多少？"}'
```

---

## 评测

项目内置三套离线评测，输出统一汇总报告：

```bash
python -m evals.eval_intent        # 意图识别：规则 / 语义 / 融合三路对比
python -m evals.eval_rag           # 混合 RAG：Recall@5 / MRR@5 / Hit@5
python -m evals.eval_e2e_judge     # 端到端四维（确定性裁判）
python -m evals.run_all_evals --llm-judge   # 一键全量 + LLM-as-a-Judge
```

参考结果（真实大模型裁判）：

| 模块 | 指标 | 结果 |
| :--- | :--- | :---: |
| 意图识别 | 三路融合准确率 | 100.00% |
| 混合 RAG | Full RAG Recall@5 / MRR@5 / Hit@5 | 100% / 100% / 100% |
| 端到端 | 意图路由准确率 | 100.00% |
| 端到端 | 相关性 / 准确性 / 完整性 / 有用性 | 5.00 / 4.80 / 4.67 / 4.93 |
| 端到端 | 综合均分（回归门控） | 4.85 / 5.0 PASS |

---

## 目录结构

```
docupilot/
├── src/
│   ├── core/          # 全局配置（Pydantic Settings）
│   ├── router/        # 三路加权意图路由器
│   ├── rag/           # 混合检索 + 本地特征哈希向量 + 种子知识库
│   ├── memory/        # 三级分层记忆（Redis / Qdrant）
│   ├── skills/        # 动态技能加载器
│   ├── agents/        # LangGraph 多智能体编排器
│   └── api/           # FastAPI 应用与数据模型
├── skills/            # 技能定义（Markdown / JSON）
├── evals/             # 意图 / 检索 / 端到端评测
├── tests/             # 单元测试（强制离线确定性运行）
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

---

## 测试

```bash
pytest -q
```

测试在 `tests/conftest.py` 中强制离线，不发起真实大模型请求，保证快速、可复现、零成本。

---

## License

MIT
