"""Generation package: system prompts, follow-up query rewriting, and native Citations API."""

# Re-export public Phase 4 symbols cleanly for RAGService and unit tests
from rag.generation.answerer import CitationAnswerer, format_page_label
from rag.generation.prompts import (
    FALLBACK_SENTINEL,
    FALLBACK_SYSTEM_PROMPT,
    GROUNDED_SYSTEM_PROMPT,
    PARTIAL_SENTINEL,
    REWRITE_SYSTEM_PROMPT,
)
from rag.generation.rewriter import QueryRewriter

__all__ = [
    "CitationAnswerer",
    "FALLBACK_SENTINEL",
    "FALLBACK_SYSTEM_PROMPT",
    "GROUNDED_SYSTEM_PROMPT",
    "PARTIAL_SENTINEL",
    "QueryRewriter",
    "REWRITE_SYSTEM_PROMPT",
    "format_page_label",
]
