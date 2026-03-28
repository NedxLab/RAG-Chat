from functools import lru_cache
from typing import List

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.constants import DEFAULT_PIPELINE_VERSION, VIDEOS_COLLECTION


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Digital Twin RAG"
    app_env: str = "dev"
    app_debug: bool = True
    api_prefix: str = "/api/v1"
    allowed_origins: List[str] | str = ["*"]
    rate_limit: str = "30/minute"

    chroma_persist_dir: str = "./data/chroma"
    chroma_collection: str = VIDEOS_COLLECTION
    pipeline_version: str = DEFAULT_PIPELINE_VERSION

    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma3:4b"

    max_media_duration_seconds: int = 600
    max_media_file_size_mb: int = 100
    data_temp_dir: str = "./data/temp"
    data_raw_dir: str = "./data/raw"
    data_processed_dir: str = "./data/processed"
    data_cache_dir: str = "./data/cache"
    torch_home_dir: str = "./data/cache/torch"

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def parse_origins(cls, value: List[str] | str) -> List[str]:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
