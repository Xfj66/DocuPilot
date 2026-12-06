import hashlib
import math
import re
from typing import Sequence

import numpy as np

from src.core.config import Settings, get_settings

TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_.\-]+|[\u4e00-\u9fff]+")


def tokenize_mixed(text: str) -> list[str]:
    """
    中英文混合轻量分词器（无 C 扩展依赖）：
    - 英文词、年份、错误码（如 2026 / 502 / GPA / SCI）保持完整词项；
    - 中文连续片段切分为单字 + 双字 N-gram，兼顾召回与词组精度。
    """
    tokens: list[str] = []
    for segment in TOKEN_SPLIT_RE.findall(text.lower()):
        if re.fullmatch(r"[a-z0-9_.\-]+", segment):
            tokens.append(segment)
        else:
            chars = list(segment)
            tokens.extend(chars)
            if len(chars) >= 2:
                tokens.extend(segment[i : i + 2] for i in range(len(segment) - 1))
    return tokens


class LocalHashEmbedder:
    """
    384 维确定性本地稠密向量编码器（Signed Feature Hashing + L2 归一化）：
    无需下载大体积模型即可与 Qdrant 余弦索引完整联动，适合离线开发与 CI 回归。
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize_mixed(text)
        if not tokens:
            return vec.tolist()

        for tok in tokens:
            # 双字词与英文专有词给予更高权重，弱化孤立单字噪声
            weight = 1.6 if len(tok) >= 2 else 0.7
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_one(text)


class DocuPilotEmbedder:
    """
    双模式向量编码器门面：
    - 默认或离线环境：使用 LocalHashEmbedder（384 维）；
    - 若配置了外部 Embedding 模型且显式开启 online_embedding：可无缝接入 OpenAIEmbeddings。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        use_online_embedding: bool = False,
        dim: int = 384,
    ) -> None:
        self.settings = settings or get_settings()
        self.dim = dim
        self._local = LocalHashEmbedder(dim=dim)
        self._online = None

        if use_online_embedding and self.settings.llm_api_key:
            try:
                from langchain_openai import OpenAIEmbeddings

                self._online = OpenAIEmbeddings(
                    api_key=self.settings.llm_api_key,
                    base_url=self.settings.llm_base_url,
                )
            except Exception:
                self._online = None

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self._online is not None:
            try:
                vecs = self._online.embed_documents(list(texts))
                if vecs:
                    self.dim = len(vecs[0])
                    return vecs
            except Exception:
                pass
        return self._local.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        if self._online is not None:
            try:
                return self._online.embed_query(text)
            except Exception:
                pass
        return self._local.embed_query(text)