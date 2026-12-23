"""Shared Pydantic v2 domain models flowing across ingestion, retrieval, generation, and API."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ParsedPage(BaseModel):
    """Single extracted page from a digital PDF lecture note or slide deck."""

    # 1-based page index matching what students see in a PDF reader
    page_number: int = Field(ge=1)
    # Cleaned reading-order text extracted from the page
    text: str
    # Detected slide title or prominent section heading (carried forward onto continuation pages)
    heading: str | None = None


class ChunkRecord(BaseModel):
    """Contiguous, structure-aware text chunk belonging to a single lecture PDF."""

    # Database row ID (None before insertion into SQLite)
    id: int | None = None
    doc_id: int
    filename: str
    doc_title: str
    chunk_index: int = Field(ge=0)
    # Inclusive 1-based page range spanned by this chunk (e.g., p. 4 or pp. 4-5)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    heading: str = ""
    # Clean raw text displayed in source cards and passed to Claude's Citations API
    content: str

    @model_validator(mode="after")
    def _validate_page_range(self) -> "ChunkRecord":
        """Guard against inverted page spans so citations always format valid page intervals."""
        if self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start.")
        return self


class RetrievedChunk(BaseModel):
    """Candidate chunk scored and ranked by the HybridRetriever."""

    chunk: ChunkRecord
    # Combined Reciprocal Rank Fusion (RRF) score used for final top-K ordering
    rrf_score: float
    # Raw cosine similarity from dense search, preserved to drive the grounding threshold gate
    dense_score: float
    # 1-based rank in SQLite FTS5 BM25 results (None when matched solely by dense search)
    bm25_rank: int | None = None


class CitationItem(BaseModel):
    """Deduplicated citation linked to an inline `[N]` marker in the generated answer."""

    # 1-based citation badge number rendered inline in the answer text
    index: int = Field(ge=1)
    filename: str
    doc_title: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    heading: str = ""
    # Character-verified substring returned by Anthropic's native Citations API
    cited_text: str
    # Full surrounding chunk text shown in expandable UI source cards
    excerpt: str

    @model_validator(mode="after")
    def _validate_page_range(self) -> "CitationItem":
        """Guard against inverted citation page spans."""
        if self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start.")
        return self


class ChatTurn(BaseModel):
    """One historical turn in a multi-turn student chat session."""

    role: Literal["user", "assistant"]
    content: str


class SessionSummary(BaseModel):
    """Sidebar metadata summarizing a saved local chat session in SQLite."""

    session_id: str
    # Short title derived from the session's first user question
    title: str
    message_count: int = Field(ge=0)
    updated_at: str


class AnswerResponse(BaseModel):
    """Complete structured answer returned by `RAGService.answer()` and `POST /api/chat`."""

    session_id: str
    # Formatted Markdown answer containing inline `[1]`, `[2]` citation markers when grounded
    answer: str
    # Explicit grounding label so UI badges clearly distinguish notes vs. general AI fallback
    grounding: Literal["notes", "partial", "general_fallback"]
    # Populated on follow-up turns when Claude Haiku rewrote the student's question
    rewritten_query: str | None = None
    citations: list[CitationItem] = Field(default_factory=list)
    # Count of candidate chunks attached as document blocks (0 on low-relevance fallback)
    sources_considered: int = Field(default=0, ge=0)


class DocumentInfo(BaseModel):
    """Summary metadata for an indexed PDF returned by `rag status` and `GET /api/documents`."""

    id: int
    filename: str
    title: str
    page_count: int = Field(ge=1)
    chunk_count: int = Field(ge=0)
    ingested_at: str


class IngestSummary(BaseModel):
    """Counts and timing returned after running incremental PDF folder ingestion."""

    added: int = Field(default=0, ge=0)
    updated: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    removed: int = Field(default=0, ge=0)
    total_chunks: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
