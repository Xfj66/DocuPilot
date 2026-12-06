import asyncio
import json
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from src.core.config import Settings, get_settings
from src.rag.embeddings import DocuPilotEmbedder


class MemoryContext(BaseModel):
    """单次对话召回的三级记忆汇总上下文。"""

    working_messages: list[dict[str, str]] = Field(default_factory=list)
    episodic_memories: list[str] = Field(default_factory=list)
    user_profile: dict[str, str] = Field(default_factory=dict)
    redis_mode: str = "memory_fallback"
    qdrant_mode: str = "memory"

    def to_prompt_text(self) -> str:
        sections: list[str] = []
        if self.user_profile:
            kv = "；".join(f"{k}={v}" for k, v in self.user_profile.items())
            sections.append(f"[用户画像] {kv}")
        if self.episodic_memories:
            ep = "\n".join(f"- {m}" for m in self.episodic_memories)
            sections.append(f"[跨会话历史情景]\n{ep}")
        if self.working_messages:
            wm = "\n".join(
                f"{m['role']}: {m['content'][:160]}" for m in self.working_messages[-4:]
            )
            sections.append(f"[近期会话工作记忆]\n{wm}")
        return "\n\n".join(sections)


class LayeredMemoryManager:
    """
    Redis + Qdrant 三级异步记忆管理器：
    - L1 Working Memory : Async Redis List（按 session_id 维护滑动窗口 + TTL）
    - L2 Episodic Memory: Qdrant 向量集合（按 user_id 过滤的跨会话摘要检索）
    - L3 User Profile   : Async Redis Hash + 本地降级（结构化用户画像属性）
    所有同步 Qdrant I/O 均通过 ThreadPoolExecutor 卸载，防止阻塞主异步事件循环。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: DocuPilotEmbedder | None = None,
        qdrant_client: QdrantClient | None = None,
        prefer_local_fallback: bool = False,
        working_window_size: int = 8,
        session_ttl_sec: int = 3600,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or DocuPilotEmbedder(self.settings)
        self.working_window_size = working_window_size
        self.session_ttl_sec = session_ttl_sec
        self.prefer_local_fallback = prefer_local_fallback

        self.episodic_collection = f"{self.settings.qdrant_collection}_episodic"
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="docupilot-mem")

        # 本地降级存储（Docker 未启动或离线单测时保证全链路零报错）
        self._fallback_working: dict[str, list[dict[str, str]]] = {}
        self._fallback_profiles: dict[str, dict[str, str]] = {}

        # Redis 异步客户端（延迟探测）
        self._redis_client: Any | None = None
        self._redis_checked: bool = False
        self.redis_mode: str = "memory_fallback"

        # Qdrant 向量客户端
        self.qdrant, self.qdrant_mode = self._init_qdrant(
            qdrant_client=qdrant_client,
            prefer_memory=prefer_local_fallback,
        )
        self._ensure_episodic_collection()

    def _init_qdrant(
        self,
        *,
        qdrant_client: QdrantClient | None,
        prefer_memory: bool,
    ) -> tuple[QdrantClient, str]:
        if qdrant_client is not None:
            return qdrant_client, "custom"
        if not prefer_memory:
            try:
                remote = QdrantClient(url=self.settings.qdrant_url, timeout=2.0)
                remote.get_collections()
                return remote, "server"
            except Exception:
                pass
        return QdrantClient(":memory:"), "memory"

    def _ensure_episodic_collection(self) -> None:
        if not self.qdrant.collection_exists(self.episodic_collection):
            self.qdrant.create_collection(
                collection_name=self.episodic_collection,
                vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE),
            )

    async def _get_redis(self) -> Any | None:
        if self.prefer_local_fallback:
            return None
        if self._redis_checked:
            return self._redis_client

        self._redis_checked = True
        try:
            import redis.asyncio as aioredis

            client = aioredis.from_url(
                self.settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=1.0,
                socket_timeout=1.5,
            )
            await client.ping()
            self._redis_client = client
            self.redis_mode = "redis_server"
            return self._redis_client
        except Exception:
            self._redis_client = None
            self.redis_mode = "memory_fallback"
            return None

    # ---------------- L1: Working Memory (Async Redis) ----------------
    async def aget_working_memory(self, session_id: str) -> list[dict[str, str]]:
        r = await self._get_redis()
        key = f"docupilot:wm:{session_id}"
        if r is not None:
            try:
                items = await r.lrange(key, -self.working_window_size, -1)
                return [json.loads(item) for item in items]
            except Exception:
                pass
        return list(self._fallback_working.get(session_id, []))[-self.working_window_size :]

    async def aappend_working_memory(self, session_id: str, role: str, content: str) -> None:
        entry = {
            "role": role,
            "content": content,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        r = await self._get_redis()
        key = f"docupilot:wm:{session_id}"
        if r is not None:
            try:
                await r.rpush(key, json.dumps(entry, ensure_ascii=False))
                await r.ltrim(key, -self.working_window_size, -1)
                await r.expire(key, self.session_ttl_sec)
                return
            except Exception:
                pass

        buf = self._fallback_working.setdefault(session_id, [])
        buf.append(entry)
        if len(buf) > self.working_window_size:
            self._fallback_working[session_id] = buf[-self.working_window_size :]

    # ---------------- L3: User Profile (Async Redis Hash) ----------------
    async def aget_user_profile(self, user_id: str) -> dict[str, str]:
        r = await self._get_redis()
        key = f"docupilot:profile:{user_id}"
        if r is not None:
            try:
                data = await r.hgetall(key)
                if data:
                    return dict(data)
            except Exception:
                pass
        return dict(self._fallback_profiles.get(user_id, {}))

    async def aupdate_user_profile(self, user_id: str, updates: dict[str, str]) -> dict[str, str]:
        if not updates:
            return await self.aget_user_profile(user_id)

        r = await self._get_redis()
        key = f"docupilot:profile:{user_id}"
        if r is not None:
            try:
                await r.hset(key, mapping=updates)
                return dict(await r.hgetall(key))
            except Exception:
                pass

        profile = self._fallback_profiles.setdefault(user_id, {})
        profile.update(updates)
        return dict(profile)

    @staticmethod
    def extract_profile_traits(query: str, entities: dict[str, str]) -> dict[str, str]:
        """从对话文本与路由实体中确定性抽取可持久化的用户画像特征。"""
        traits: dict[str, str] = {}
        if "专硕" in query:
            traits["degree_track"] = "专业学位硕士（专硕）"
        elif "学硕" in query:
            traits["degree_track"] = "学术学位硕士（学硕）"
        elif "博士" in query:
            traits["degree_track"] = "博士研究生"

        grade_match = re.search(r"(研一|研二|研三|202\d级)", query)
        if grade_match:
            traits["grade"] = grade_match.group(1)

        dorm_match = re.search(r"([东西南北]区?\d+栋|\d+栋\d+室?)", query)
        if dorm_match:
            traits["location_hint"] = dorm_match.group(1)
        elif "location" in entities:
            traits["location_hint"] = entities["location"]

        if "domain_topic" in entities:
            traits["last_focus_topic"] = entities["domain_topic"]

        return traits

    # ---------------- L2: Episodic Memory (Qdrant in ThreadPool) ----------------
    def _sync_search_episodic(self, user_id: str, query: str, top_k: int) -> list[str]:
        q_vec = self.embedder.embed_query(query)
        resp = self.qdrant.query_points(
            collection_name=self.episodic_collection,
            query=q_vec,
            query_filter=Filter(
                must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
            ),
            limit=top_k,
        )
        memories: list[str] = []
        for pt in resp.points:
            if pt.score >= 0.12 and pt.payload and pt.payload.get("summary"):
                memories.append(str(pt.payload["summary"]))
        return memories

    def _sync_write_episodic(
        self,
        user_id: str,
        session_id: str,
        summary: str,
        intent: str,
    ) -> None:
        vec = self.embedder.embed_one(summary) if hasattr(self.embedder, "embed_one") else self.embedder.embed_query(summary)
        pt = PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={
                "user_id": user_id,
                "session_id": session_id,
                "intent": intent,
                "summary": summary,
                "ts": datetime.now(timezone.utc).isoformat(),
            },
        )
        self.qdrant.upsert(collection_name=self.episodic_collection, points=[pt])

    async def arecall_episodic_memory(
        self, user_id: str, query: str, *, top_k: int = 3
    ) -> list[str]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, self._sync_search_episodic, user_id, query, top_k
        )

    async def awrite_episodic_memory(
        self, user_id: str, session_id: str, summary: str, intent: str
    ) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            self._executor, self._sync_write_episodic, user_id, session_id, summary, intent
        )

    # ---------------- 统一并发召回与回写门面 ----------------
    async def arecall_context(
        self,
        *,
        user_id: str,
        session_id: str,
        query: str,
        episodic_top_k: int = 3,
    ) -> MemoryContext:
        """并发拉取 L1 工作记忆、L2 跨会话情景记忆与 L3 用户画像，降低端到端延迟。"""
        working_task = self.aget_working_memory(session_id)
        profile_task = self.aget_user_profile(user_id)
        episodic_task = self.arecall_episodic_memory(user_id, query, top_k=episodic_top_k)

        working_msgs, profile, episodic = await asyncio.gather(
            working_task, profile_task, episodic_task
        )
        return MemoryContext(
            working_messages=working_msgs,
            episodic_memories=episodic,
            user_profile=profile,
            redis_mode=self.redis_mode,
            qdrant_mode=self.qdrant_mode,
        )

    async def apersist_turn(
        self,
        *,
        user_id: str,
        session_id: str,
        query: str,
        answer: str,
        intent: str,
        entities: dict[str, str],
    ) -> None:
        """回合结束后并发更新三级记忆。"""
        traits = self.extract_profile_traits(query, entities)
        compact_summary = f"[{intent}] 用户咨询: {query[:90]} | 结论要点: {answer[:140]}"

        await asyncio.gather(
            self.aappend_working_memory(session_id, "user", query),
            self.aappend_working_memory(session_id, "assistant", answer[:300]),
            self.aupdate_user_profile(user_id, traits),
            self.awrite_episodic_memory(user_id, session_id, compact_summary, intent),
        )