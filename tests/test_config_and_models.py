"""Offline unit tests for Phase 1 configuration loading and shared domain models."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag.config import Settings, get_settings
from rag.models import (
    AnswerResponse,
    ChatTurn,
    ChunkRecord,
    CitationItem,
    DocumentInfo,
    IngestSummary,
    ParsedPage,
    RetrievedChunk,
    SessionSummary,
)


def test_settings_defaults_without_dotenv() -> None:
    """Verify default model IDs, paths, and retrieval knobs load cleanly without a `.env` file."""
    # Pass _env_file=None so developer-local `.env` entries cannot affect unit-test determinism
    settings = Settings(_env_file=None)

    assert settings.claude_model == "claude-sonnet-5-5"
    assert settings.claude_rewrite_model == "claude-haiku-5-5"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.pdf_dir == Path("data/pdfs")
    assert settings.db_path == Path("data/rag.db")
    assert settings.top_k == 6
    assert settings.min_relevance_score == pytest.approx(0.40)
    assert settings.cors_origins == [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://localhost:3000",
    ]
    assert settings.fastembed_cache_dir is None
    assert settings.warm_up_embedder_on_startup is False

    # Blank FASTEMBED_CACHE_DIR="" in `.env` must normalize to None rather than Path(".")
    blank_cache = Settings(_env_file=None, fastembed_cache_dir="   ")
    assert blank_cache.fastembed_cache_dir is None

    # Verify SessionSummary validates saved sidebar chat metadata
    summary = SessionSummary(
        session_id="sess-1",
        title="What is A* search?",
        message_count=4,
        updated_at="2026-12-23T00:00:00+00:00",
    )
    assert summary.message_count == 4


def test_settings_cors_origins_parsing() -> None:
    """Verify comma-separated, blank, and list CORS origin inputs normalize cleanly."""
    # Comma-separated string with extra whitespace and trailing comma
    csv_settings = Settings(
        _env_file=None,
        cors_origins="http://localhost:3000, https://ai.uni.edu , ",
    )
    assert csv_settings.cors_origins == ["http://localhost:3000", "https://ai.uni.edu"]

    # Blank string should fall back safely to local-only origins instead of wildcard
    blank_settings = Settings(_env_file=None, cors_origins="   ")
    assert blank_settings.cors_origins == [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://localhost:3000",
    ]

    # Direct list input should pass through unchanged
    list_settings = Settings(_env_file=None, cors_origins=["https://example.edu"])
    assert list_settings.cors_origins == ["https://example.edu"]


def test_settings_validation_bounds() -> None:
    """Verify invalid numeric bounds and overlap >= chunk_size raise ValidationError."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, top_k=0)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, min_relevance_score=1.5)

    # Overlap equal to or exceeding chunk size prevents forward progress in sliding chunkers
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size_chars=500, chunk_overlap_chars=500)


def test_settings_require_api_key() -> None:
    """Verify require_api_key rejects blank keys and trims valid keys."""
    empty_settings = Settings(_env_file=None, anthropic_api_key="   ")
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        empty_settings.require_api_key()

    valid_settings = Settings(_env_file=None, anthropic_api_key="  sk-ant-test-123  ")
    assert valid_settings.require_api_key() == "sk-ant-test-123"


def test_get_settings_is_cached() -> None:
    """Verify get_settings returns the cached instance across repeated calls."""
    get_settings.cache_clear()
    try:
        first = get_settings()
        second = get_settings()
        assert first is second
    finally:
        # Clear cache after test so subsequent tests do not inherit stale state
        get_settings.cache_clear()


def test_domain_models_valid_and_invariants() -> None:
    """Verify all 8 domain models instantiate cleanly and enforce page/role/grounding invariants."""
    page = ParsedPage(page_number=1, text="Breadth-first search", heading="Uninformed Search")
    chunk = ChunkRecord(
        doc_id=1,
        filename="Week02_Search.pdf",
        doc_title="Week 02 Search",
        chunk_index=0,
        page_start=1,
        page_end=2,
        heading=page.heading or "",
        content="BFS expands the shallowest unexpanded node.",
    )
    retrieved = RetrievedChunk(chunk=chunk, rrf_score=0.032, dense_score=0.81, bm25_rank=1)
    citation = CitationItem(
        index=1,
        filename=chunk.filename,
        doc_title=chunk.doc_title,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        heading=chunk.heading,
        cited_text="BFS expands the shallowest unexpanded node.",
        excerpt=chunk.content,
    )
    turn = ChatTurn(role="user", content="How does BFS choose the next node?")
    answer = AnswerResponse(
        session_id="sess-1",
        answer="BFS expands the shallowest unexpanded node [1].",
        grounding="notes",
        citations=[citation],
        sources_considered=1,
    )
    doc_info = DocumentInfo(
        id=1,
        filename="Week02_Search.pdf",
        title="Week 02 Search",
        page_count=12,
        chunk_count=18,
        ingested_at="2026-12-07T00:00:00+00:00",
    )
    summary = IngestSummary(added=1, total_chunks=18, elapsed_seconds=0.42)

    assert retrieved.dense_score == pytest.approx(0.81)
    assert turn.role == "user"
    assert answer.citations[0].index == 1
    assert doc_info.chunk_count == 18
    assert summary.added == 1

    # Inverted page ranges must be rejected on both ChunkRecord and CitationItem
    with pytest.raises(ValidationError):
        ChunkRecord(
            doc_id=1,
            filename="bad.pdf",
            doc_title="Bad",
            chunk_index=0,
            page_start=5,
            page_end=3,
            content="invalid span",
        )

    with pytest.raises(ValidationError):
        CitationItem(
            index=1,
            filename="bad.pdf",
            doc_title="Bad",
            page_start=4,
            page_end=2,
            cited_text="quote",
            excerpt="excerpt",
        )

    # Strict literals must reject unknown roles or grounding modes
    with pytest.raises(ValidationError):
        ChatTurn(role="system", content="not allowed")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        AnswerResponse(
            session_id="s1",
            answer="hi",
            grounding="guessed",  # type: ignore[arg-type]
        )
