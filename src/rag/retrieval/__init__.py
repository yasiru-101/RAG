"""Retrieval package: local embeddings, SQLite FTS5 + vector store, and hybrid RRF search."""

# Re-export public Phase 3 symbols cleanly for generation, service, and tests
from rag.retrieval.embeddings import Embedder, FastEmbedder
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.store import SQLiteRAGStore, sanitize_fts_query

__all__ = [
    "Embedder",
    "FastEmbedder",
    "HybridRetriever",
    "SQLiteRAGStore",
    "sanitize_fts_query",
]
