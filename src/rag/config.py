"""Typed application configuration loaded from `.env` and environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Central runtime configuration shared across CLI, ingestion, retrieval, and FastAPI."""

    # Load from local `.env` when present while ignoring unrelated shell environment variables
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Anthropic API credentials and model IDs (key validated lazily on live query calls)
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-5-5"
    claude_rewrite_model: str = "claude-haiku-5-5"

    # Local ONNX embedding model identifier and optional pinned cache directory (e.g. in Docker)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    fastembed_cache_dir: Path | None = None
    # Pre-load ONNX weights during FastAPI startup when enabled in container environments
    warm_up_embedder_on_startup: bool = False

    # Filesystem locations for input lecture PDFs and the persistent SQLite index
    pdf_dir: Path = Path("data/pdfs")
    db_path: Path = Path("data/rag.db")

    # Chunking bounds tuned for digital university lecture notes and slides
    chunk_size_chars: int = Field(default=1800, ge=300, le=8000)
    chunk_overlap_chars: int = Field(default=250, ge=0, le=1000)

    # Hybrid retrieval and Reciprocal Rank Fusion (RRF) parameters
    top_k: int = Field(default=6, ge=1, le=20)
    dense_candidates: int = Field(default=20, ge=5, le=100)
    bm25_candidates: int = Field(default=20, ge=5, le=100)
    rrf_k: int = Field(default=60, ge=1)

    # Grounding relevance threshold and bounded multi-turn conversation window
    min_relevance_score: float = Field(default=0.40, ge=0.0, le=1.0)
    max_history_turns: int = Field(default=6, ge=0, le=20)

    # Local-only default CORS origins (supports the built-in UI and local Next.js web/ app)
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://localhost:3000",
        ]
    )

    @field_validator("fastembed_cache_dir", mode="before")
    @classmethod
    def _empty_cache_dir_to_none(cls, value: str | Path | None) -> Path | str | None:
        """Treat blank `FASTEMBED_CACHE_DIR=` entries in `.env` as None instead of `Path('.')`."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        """Parse comma-separated origin strings or pass a list of origin strings through."""
        if isinstance(value, str):
            # Split on commas and discard empty fragments so trailing commas do not break CORS
            origins = [item.strip() for item in value.split(",") if item.strip()]
            # Fall back to safe local origins if the env variable is blank
            return origins or [
                "http://127.0.0.1:8000",
                "http://localhost:8000",
                "http://localhost:3000",
            ]
        return value

    @model_validator(mode="after")
    def _validate_chunk_overlap(self) -> "Settings":
        """Ensure chunk overlap is strictly smaller than chunk size for forward progress."""
        # Equal or larger overlap would prevent sliding-window chunkers from advancing
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("chunk_overlap_chars must be strictly less than chunk_size_chars.")
        return self

    def require_api_key(self) -> str:
        """Validate and return a non-empty Anthropic API key before making live Claude calls."""
        key = self.anthropic_api_key.strip()
        # Defer key enforcement to query time so `rag ingest` and `rag status` work offline
        if not key:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. Add it to your .env file before querying Claude."
            )
        return key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance so `.env` is parsed once per process."""
    return Settings()
