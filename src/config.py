"""Repository paths, environment settings and JSON logging."""

import json
import logging
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import ClassVar

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_RERANKER = "BAAI/bge-reranker-base"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    openai_gen_model: str = "gpt-6-luna"
    openai_judge_model: str = "gpt-6.2-sol"
    openai_embed_model: str = "text-embedding-3-small"
    reranker_model: str = BASE_RERANKER
    redis_url: str = "redis://localhost:6379/0"

    repo_root: ClassVar[Path] = REPO_ROOT
    data_dir: ClassVar[Path] = REPO_ROOT / "data"
    openai_cache_path: ClassVar[Path] = data_dir / "cache" / "openai_cache.db"
    raw_pdfs_dir: ClassVar[Path] = data_dir / "raw_pdfs"
    parsed_dir: ClassVar[Path] = data_dir / "parsed"
    qdrant_db_dir: ClassVar[Path] = data_dir / "qdrant_db"
    benchmarks_dir: ClassVar[Path] = data_dir / "benchmarks"
    results_dir: ClassVar[Path] = REPO_ROOT / "results"

    @field_validator("openai_base_url", "openai_api_key", mode="before")
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        return (value.strip() or None) if isinstance(value, str) else value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reload_settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            event["exception"] = self.formatException(record.exc_info)
        return json.dumps(event, ensure_ascii=False, default=str)


def configure_logging(level: int | str = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(_JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler])
