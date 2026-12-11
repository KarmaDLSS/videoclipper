"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration for FastAPI, Celery, Redis, Qdrant, and ML defaults."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Vision RAG Video Search Engine"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "video_frames"
    qdrant_upsert_batch_size: int = 128

    upload_dir: Path = Path("data/uploads")
    video_dir: Path = Path("data/videos")
    max_chunk_size_bytes: int = 10 * 1024 * 1024  # 10 MiB hard ceiling per chunk

    clip_model_name: str = "openai/clip-vit-base-patch32"
    embedding_dim: int = 512
    default_sample_fps: float = 1.0
    default_batch_size: int = 32
    text_encoder_workers: int = 2

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def ensure_directories(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.video_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
