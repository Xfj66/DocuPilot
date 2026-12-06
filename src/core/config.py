from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """DocuPilot 全局配置：支持环境变量与 .env 文件加载。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DocuPilot"
    app_env: str = "dev"

    # OpenAI 兼容大模型接口（支持 DeepSeek / Qwen / OpenAI）
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_timeout_sec: float = 15.0

    # 后端存储基础设施
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "docupilot_kb"

    # 意图路由权重配置（三路融合）
    router_weight_pattern: float = 0.35
    router_weight_semantic: float = 0.30
    router_weight_llm: float = 0.35
    router_compound_threshold: float = 0.24


@lru_cache
def get_settings() -> Settings:
    return Settings()