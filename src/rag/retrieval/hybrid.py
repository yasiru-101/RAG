"""Hybrid dense + FTS5 BM25 retrieval combined via Reciprocal Rank Fusion (RRF)."""

from rag.config import Settings
from rag.models import RetrievedChunk
from rag.retrieval.embeddings import Embedder
from rag.retrieval.store import SQLiteRAGStore


class HybridRetriever:
    """Combines semantic vector similarity and BM25 lexical ranks using RRF."""

    def __init__(
        self,
        store: SQLiteRAGStore,
        embedder: Embedder,
        settings: Settings,
    ) -> None:
        """Bind storage, embedder, and retrieval settings."""
        self.store = store
        self.embedder = embedder
        self.settings = settings

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """
        Retrieve the top-K most relevant chunks for a standalone search query.

        Returns candidates ordered descending by RRF score while guaranteeing accurate
        `dense_score` values (even for chunks discovered solely by BM25) so downstream
        grounding gates remain reliable.
        """
        if not query.strip():
            return []

        k_final = top_k or self.settings.top_k
        rrf_k = self.settings.rrf_k

        # 1. Dense semantic search over cached float32 vectors
        query_vec = self.embedder.embed_query(query)
        dense_hits = self.store.search_dense(query_vec, limit=self.settings.dense_candidates)
        # Empty dense results indicate an empty index (no chunks stored yet)
        if not dense_hits:
            return []

        # 2. Lexical BM25 search via sanitized FTS5 MATCH query
        bm25_ids = self.store.search_bm25(query, limit=self.settings.bm25_candidates)

        dense_scores: dict[int, float] = {cid: score for cid, score in dense_hits}
        dense_ranks: dict[int, int] = {
            cid: rank for rank, (cid, _) in enumerate(dense_hits, start=1)
        }
        bm25_ranks: dict[int, int] = {cid: rank for rank, cid in enumerate(bm25_ids, start=1)}

        # 3. Fuse rankings over candidate union using Reciprocal Rank Fusion (scale-free)
        rrf_scores: dict[int, float] = {}
        for cid in set(dense_ranks) | set(bm25_ranks):
            score = 0.0
            if cid in dense_ranks:
                score += 1.0 / (rrf_k + dense_ranks[cid])
            if cid in bm25_ranks:
                score += 1.0 / (rrf_k + bm25_ranks[cid])
            rrf_scores[cid] = score

        # Deterministic sort: highest RRF first, tie-break by dense score then ascending ID
        sorted_ids = sorted(
            rrf_scores,
            key=lambda cid: (-rrf_scores[cid], -dense_scores.get(cid, float("-inf")), cid),
        )[:k_final]

        # Backfill exact cosine scores for BM25-only hits outside `dense_candidates`
        missing_dense_ids = [cid for cid in sorted_ids if cid not in dense_scores]
        if missing_dense_ids:
            dense_scores.update(self.store.score_chunks_dense(query_vec, missing_dense_ids))

        chunk_map = self.store.fetch_chunks_by_ids(sorted_ids)

        results: list[RetrievedChunk] = []
        for cid in sorted_ids:
            if cid not in chunk_map:
                continue
            results.append(
                RetrievedChunk(
                    chunk=chunk_map[cid],
                    rrf_score=rrf_scores[cid],
                    dense_score=dense_scores.get(cid, 0.0),
                    bm25_rank=bm25_ranks.get(cid),
                )
            )
        return results
