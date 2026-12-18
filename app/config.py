"""Environment-driven configuration (12-factor): env vars or a local `.env` file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")


def resolve_path(path: str) -> Path:
    """Resolve a possibly-relative path against the project root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT_DIR / p


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    # LLM gateway
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    temperature: float = 0.1
    # vector memory
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_prefix: str = "analyst"
    embedding_provider: str = "fastembed"  # fastembed | hash
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # pipeline
    max_retries: int = 2
    max_result_rows: int = 500
    max_question_chars: int = 500
    data_dir: str = "data"
    # sandbox
    sandbox_mode: str = "subprocess"  # subprocess | inprocess
    sandbox_timeout_s: int = 20
    sandbox_memory_mb: int = 3072
    # persistence + ops
    runs_db: str = "data/runs.db"
    log_format: str = "text"  # text | json
    # public-demo protection
    api_key: str = ""
    rate_limit_per_minute: int = 20
    app_password: str = ""
    max_queries_per_session: int = 30

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
            gemini_api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", ""),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            groq_api_key=os.getenv("GROQ_API_KEY", ""),
            groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            temperature=_float("LLM_TEMPERATURE", 0.1),
            qdrant_url=os.getenv("QDRANT_URL", "").strip(),
            qdrant_api_key=os.getenv("QDRANT_API_KEY", "").strip(),
            qdrant_prefix=os.getenv("QDRANT_COLLECTION_PREFIX", "analyst"),
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", "fastembed").strip().lower(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            max_retries=max(0, _int("MAX_RETRIES", 2)),
            max_result_rows=max(10, _int("MAX_RESULT_ROWS", 500)),
            max_question_chars=max(50, _int("MAX_QUESTION_CHARS", 500)),
            data_dir=os.getenv("DATA_DIR", "data"),
            sandbox_mode=os.getenv("SANDBOX_MODE", "subprocess").strip().lower(),
            sandbox_timeout_s=max(2, _int("SANDBOX_TIMEOUT_S", 20)),
            sandbox_memory_mb=max(0, _int("SANDBOX_MEMORY_MB", 3072)),
            runs_db=os.getenv("RUNS_DB", "data/runs.db"),
            log_format=os.getenv("LOG_FORMAT", "text").strip().lower(),
            api_key=os.getenv("API_KEY", ""),
            rate_limit_per_minute=max(0, _int("RATE_LIMIT_PER_MINUTE", 20)),
            app_password=os.getenv("APP_PASSWORD", ""),
            max_queries_per_session=max(0, _int("MAX_QUERIES_PER_SESSION", 30)),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings object."""
    return Settings.from_env()
