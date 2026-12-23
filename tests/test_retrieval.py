"""Offline unit and integration tests for Phase 3 embeddings, SQLite FTS5/vector store, and RRF."""

from pathlib import Path
import sys
import types

import numpy as np
import pymupdf
import pytest

from rag.config import Settings
from rag.ingestion import ingest_directory
from rag.models import ChunkRecord
from rag.retrieval import FastEmbedder, HybridRetriever, SQLiteRAGStore, sanitize_fts_query


class _KeywordTopicEmbedder:
    """
    Deterministic offline embedder mapping AI topics onto orthogonal unit axes.

    Axes:
    0 -> Search / A* / heuristic / BFS / DFS
    1 -> Adversarial / minimax / alpha-beta
    2 -> Probability / Bayes / conditional
    3 -> Reinforcement / Q-learning / MDP
    4 -> Fallback baseline (ensures non-zero unit norm for arbitrary queries)
    """

    _AXES = [
        ("search", "a*", "heuristic", "admissible", "bfs", "dfs", "frontier"),
        ("adversarial", "minimax", "alpha-beta", "pruning", "game"),
        ("probability", "bayes", "bayesian", "conditional", "p(a|b)"),
        ("reinforcement", "q-learning", "sarsa", "mdp", "bellman", "reward"),
    ]

    def _encode(self, text: str) -> np.ndarray:
        """Encode one text string into a normalized 5D topic vector."""
        low = text.lower()
        vec = np.zeros(5, dtype=np.float32)
        for idx, keywords in enumerate(self._AXES):
            # Count distinct keyword hits on this axis so multi-term matches get stronger signal
            vec[idx] = float(sum(1 for kw in keywords if kw in low))
        # Add small baseline weight on axis 4 so unrelated text still yields valid unit vector
        vec[4] = 0.2
        return (vec / np.linalg.norm(vec)).astype(np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of chunk texts into an L2-normalized float32 matrix."""
        if not texts:
            return np.empty((0, 5), dtype=np.float32)
        return np.vstack([self._encode(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string into an L2-normalized 1D float32 vector."""
        return self._encode(query)


def _make_chunk(
    *,
    doc_id: int = 0,
    filename: str = "Lecture.pdf",
    doc_title: str = "Lecture",
    chunk_index: int = 0,
    page_start: int = 1,
    page_end: int = 1,
    heading: str = "",
    content: str = "",
) -> ChunkRecord:
    """Build a ChunkRecord helper for SQLiteRAGStore tests."""
    return ChunkRecord(
        doc_id=doc_id,
        filename=filename,
        doc_title=doc_title,
        chunk_index=chunk_index,
        page_start=page_start,
        page_end=page_end,
        heading=heading,
        content=content,
    )


def test_fast_embedder_lazy_loads_l2_normalizes_and_applies_bge_query_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify FastEmbedder lazy-loads ONNX weights, L2-normalizes vectors, and prefixes BGE queries."""
    recorded_calls: list[list[str]] = []
    init_count = 0

    class _MockTextEmbedding:
        """Minimal drop-in substitute for `fastembed.TextEmbedding`."""

        def __init__(self, model_name: str) -> None:
            nonlocal init_count
            init_count += 1
            self.model_name = model_name

        def embed(self, texts: list[str]):
            recorded_calls.append(list(texts))
            # Return unnormalized vectors so we confirm FastEmbedder performs L2 normalization
            return iter([[3.0, 4.0, 0.0] for _ in texts])

    fake_module = types.SimpleNamespace(TextEmbedding=_MockTextEmbedding)
    monkeypatch.setitem(sys.modules, "fastembed", fake_module)

    embedder = FastEmbedder(model_name="BAAI/bge-small-en-v1.5")
    # Lazy initialization: constructor and empty document batches must not instantiate the model
    assert init_count == 0
    empty_mat = embedder.embed_documents([])
    assert empty_mat.shape == (0, 0)
    assert init_count == 0

    doc_vecs = embedder.embed_documents(["A* heuristic search", "Minimax pruning"])
    assert init_count == 1
    assert doc_vecs.dtype == np.float32
    assert doc_vecs.shape == (2, 3)
    assert np.allclose(np.linalg.norm(doc_vecs, axis=1), 1.0, atol=1e-5)
    # Document chunks must NOT receive the query instruction prefix
    assert recorded_calls[0] == ["A* heuristic search", "Minimax pruning"]

    q_vec = embedder.embed_query("admissible heuristic")
    assert q_vec.dtype == np.float32
    assert q_vec.shape == (3,)
    assert np.isclose(np.linalg.norm(q_vec), 1.0, atol=1e-5)
    assert recorded_calls[1][0].startswith(
        "Represent this sentence for searching relevant passages: "
    )

    # Non-BGE models should receive raw query strings without the BGE prefix
    other = FastEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
    other.embed_query("admissible heuristic")
    assert recorded_calls[2] == ["admissible heuristic"]


def test_fast_embedder_cache_dir_and_warm_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify FastEmbedder forwards cache_dir to TextEmbedding and warm_up loads immediately."""
    captured: list[dict] = []

    class _MockCachedEmbedding:
        """Captures constructor kwargs and stubs `.embed()`."""

        def __init__(self, **kwargs) -> None:
            captured.append(kwargs)

        def embed(self, texts: list[str]):
            return iter([[1.0, 0.0] for _ in texts])

    fake_module = types.SimpleNamespace(TextEmbedding=_MockCachedEmbedding)
    monkeypatch.setitem(sys.modules, "fastembed", fake_module)

    cache_path = tmp_path / "model_cache"
    embedder = FastEmbedder(model_name="BAAI/bge-small-en-v1.5", cache_dir=cache_path)
    assert captured == []

    # Calling warm_up() must trigger model creation eagerly before any user query arrives
    embedder.warm_up()
    assert captured == [
        {"model_name": "BAAI/bge-small-en-v1.5", "cache_dir": str(cache_path)}
    ]


def test_sanitize_fts_query_handles_ai_notation_and_fts_operators() -> None:
    """Verify FTS5 sanitization keeps 'A'/'Q', escapes boolean keywords, and handles symbols."""
    q_astar = sanitize_fts_query("What is A* search?")
    assert '"A"' in q_astar
    assert '"search"' in q_astar
    assert "*" not in q_astar

    q_learning = sanitize_fts_query("Q-learning vs SARSA")
    assert '"Q"' in q_learning
    assert '"learning"' in q_learning
    assert '"SARSA"' in q_learning

    q_ab = sanitize_fts_query("alpha-beta pruning")
    assert q_ab == '"alpha" OR "beta" OR "pruning"'

    # Stray single-letter noise (like 'x') is dropped while boolean keywords get double-quoted
    q_ops = sanitize_fts_query("P(A|B) AND NOT OR NEAR x")
    assert '"AND"' in q_ops
    assert '"NOT"' in q_ops
    assert '"x"' not in q_ops

    # Pure single-char tokens like O(n^2) are filtered safely to "", while mixed queries keep words
    assert sanitize_fts_query("O(n^2)") == ""
    assert sanitize_fts_query("time complexity O(n^2)") == '"time" OR "complexity"'
    # Pure punctuation yields empty string so search_bm25 returns [] cleanly
    assert sanitize_fts_query("*** ??? --- ()") == ""


def test_sqlite_store_dense_bm25_cascade_delete_and_cross_connection_cache_refresh(
    tmp_path: Path,
) -> None:
    """Verify dense search, safe BM25 queries, cross-connection cache reload, and cascade delete."""
    db_path = tmp_path / "rag.db"
    embedder = _KeywordTopicEmbedder()

    with SQLiteRAGStore(db_path) as store:
        c_search = [
            _make_chunk(
                filename="Week02.pdf",
                doc_title="Week 02 Search",
                chunk_index=0,
                page_start=1,
                page_end=1,
                heading="A* Search",
                content="A* uses f(n) = g(n) + h(n) with an admissible heuristic.",
            )
        ]
        c_adv = [
            _make_chunk(
                filename="Week03.pdf",
                doc_title="Week 03 Games",
                chunk_index=0,
                page_start=2,
                page_end=2,
                heading="Alpha-Beta Pruning",
                content="Minimax with alpha-beta pruning avoids searching dominated branches.",
            ),
            _make_chunk(
                filename="Week03.pdf",
                doc_title="Week 03 Games",
                chunk_index=1,
                page_start=3,
                page_end=3,
                heading="Conditional Probability",
                content="Bayes rule computes P(A|B) with complexity O(n^2) in worst case.",
            ),
        ]

        store.upsert_document(
            filename="Week02.pdf",
            title="Week 02 Search",
            sha256="hash2",
            page_count=1,
            chunks=c_search,
            embeddings=embedder.embed_documents([c.content for c in c_search]),
        )
        store.upsert_document(
            filename="Week03.pdf",
            title="Week 03 Games",
            sha256="hash3",
            page_count=3,
            chunks=c_adv,
            embeddings=embedder.embed_documents([c.content for c in c_adv]),
        )

        # Dense search ranks the A* chunk first for heuristic query
        q_vec = embedder.embed_query("admissible heuristic A*")
        dense_hits = store.search_dense(q_vec, limit=5)
        hydrated = store.fetch_chunks_by_ids([cid for cid, _ in dense_hits])
        assert hydrated[dense_hits[0][0]].filename == "Week02.pdf"

        # Tricky AI notation must execute cleanly without sqlite3.OperationalError
        for tricky in (
            "What is A* search?",
            "alpha-beta pruning",
            "P(A|B) AND NOT OR",
            "O(n^2)",
        ):
            bm25_hits = store.search_bm25(tricky, limit=5)
            assert isinstance(bm25_hits, list)

        assert len(store.search_bm25("alpha-beta pruning", limit=5)) >= 1

        # Cross-connection hot reload: write from a 2nd store instance (like `rag ingest`)
        with SQLiteRAGStore(db_path) as writer_store:
            c_rl = [
                _make_chunk(
                    filename="Week09.pdf",
                    doc_title="Week 09 RL",
                    chunk_index=0,
                    page_start=1,
                    page_end=1,
                    heading="Q-Learning",
                    content="Q-learning updates Bellman Q-values off-policy in an MDP.",
                )
            ]
            writer_store.upsert_document(
                filename="Week09.pdf",
                title="Week 09 RL",
                sha256="hash9",
                page_count=1,
                chunks=c_rl,
                embeddings=embedder.embed_documents([c.content for c in c_rl]),
            )

        # Existing open store instance must detect PRAGMA data_version change automatically
        rl_hits = store.search_dense(embedder.embed_query("Bellman MDP Q-learning"), limit=5)
        rl_chunks = store.fetch_chunks_by_ids([cid for cid, _ in rl_hits])
        assert rl_chunks[rl_hits[0][0]].filename == "Week09.pdf"

        # Deleting a document must cascade-remove both `chunks` rows and `chunks_fts` rows
        store.delete_document("Week03.pdf")
        assert store.count_chunks() == 2
        assert store.search_bm25("minimax pruning", limit=5) == []


def test_hybrid_retriever_rrf_boost_and_bm25_only_true_dense_score(tmp_path: Path) -> None:
    """Verify RRF promotes dual-signal chunks and backfills true dense_score for BM25-only hits."""
    db_path = tmp_path / "rag.db"
    embedder = _KeywordTopicEmbedder()

    with SQLiteRAGStore(db_path) as store:
        # Insert 6 chunks where chunk #5 matches the exact rare keyword 'bellman' but falls
        # outside a tight dense_candidates=5 cutoff when querying an A* + Bellman combo
        chunks = [
            _make_chunk(
                filename="Doc.pdf",
                doc_title="AI Notes",
                chunk_index=i,
                heading=f"Slide {i}",
                content="A* heuristic search with admissible frontier expansion."
                if i < 4
                else (
                    "Reinforcement learning MDP policy with A* comparison."
                    if i == 4
                    else "Exact bellman optimality equation in reinforcement learning."
                ),
            )
            for i in range(6)
        ]
        # Build explicit orthogonal vectors so chunk 5 ranks 6th in dense (outside limit=5)
        vectors = np.array(
            [
                [0.98, 0.0, 0.0, 0.1, 0.17],  # 0: top dense
                [0.95, 0.0, 0.0, 0.1, 0.29],  # 1: 2nd dense
                [0.92, 0.0, 0.0, 0.1, 0.37],  # 2: 3rd dense
                [0.89, 0.0, 0.0, 0.1, 0.44],  # 3: 4th dense
                [0.86, 0.0, 0.0, 0.1, 0.50],  # 4: 5th dense (still contains 'A*')
                [0.65, 0.0, 0.0, 0.65, 0.39],  # 5: 6th dense (excluded by dense_candidates=5), #1 BM25 for 'bellman'
            ],
            dtype=np.float32,
        )
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        store.upsert_document(
            filename="Doc.pdf",
            title="AI Notes",
            sha256="h1",
            page_count=6,
            chunks=chunks,
            embeddings=vectors,
        )

        settings = Settings(
            _env_file=None,
            db_path=db_path,
            top_k=6,
            dense_candidates=5,
            bm25_candidates=10,
            rrf_k=60,
        )
        retriever = HybridRetriever(store=store, embedder=embedder, settings=settings)

        # Query matches chunk 5 strongly in BM25 ('bellman') while chunks 0..4 tie in dense
        results = retriever.retrieve("A* heuristic bellman")
        by_idx = {r.chunk.chunk_index: r for r in results}

        # Chunk 5 was BM25-only outside dense_candidates=5, yet its true dense_score is backfilled
        assert 5 in by_idx
        assert by_idx[5].bm25_rank == 1
        assert by_idx[5].dense_score > 0.30

        # Chunk 4 appears in BOTH dense_candidates and BM25 ('A*') so RRF boosts it above
        # dense-only chunks or single-list chunks with lower combined rank
        assert by_idx[0].rrf_score > by_idx[3].rrf_score


def test_sqlite_store_chat_session_history_window_and_clear(tmp_path: Path) -> None:
    """Verify multi-turn history returns bounded chronological turns and session reset is isolated."""
    db_path = tmp_path / "rag.db"
    with SQLiteRAGStore(db_path) as store:
        for turn_num in range(1, 5):
            store.append_turn("sess-a", f"Q{turn_num}", f"A{turn_num}")
        store.append_turn("sess-b", "Other Q", "Other A")

        # Asking for max_turns=2 returns the latest 2 pairs (4 messages) oldest -> newest
        recent = store.get_history("sess-a", max_turns=2)
        assert [(t.role, t.content) for t in recent] == [
            ("user", "Q3"),
            ("assistant", "A3"),
            ("user", "Q4"),
            ("assistant", "A4"),
        ]
        assert store.get_history("sess-a", max_turns=0) == []

        # Clearing sess-a leaves sess-b untouched
        store.clear_session("sess-a")
        assert store.get_history("sess-a", max_turns=6) == []
        assert len(store.get_history("sess-b", max_turns=6)) == 2


def test_sqlite_store_list_sessions_and_full_messages(tmp_path: Path) -> None:
    """Verify sidebar session listing sorts newest-first and truncates long first questions."""
    db_path = tmp_path / "rag.db"
    long_q = "Explain how backpropagation computes gradients across multiple hidden layers in detail"
    with SQLiteRAGStore(db_path) as store:
        store.append_turn("sess-old", long_q, "Backprop applies the chain rule.")
        store.append_turn("sess-old", "And learning rate?", "It scales each weight step.")
        store.append_turn("sess-new", "What is SSE?", "Sum of Squared Errors.")

        sessions = store.list_sessions(limit=10)
        assert [s.session_id for s in sessions] == ["sess-new", "sess-old"]
        assert sessions[0].title == "What is SSE?"
        assert sessions[0].message_count == 2
        assert sessions[1].message_count == 4
        assert sessions[1].title.endswith("...")
        assert len(sessions[1].title) == 60

        full_old = store.get_session_messages("sess-old")
        assert [t.role for t in full_old] == ["user", "assistant", "user", "assistant"]
        assert full_old[0].content == long_q
        assert full_old[-1].content == "It scales each weight step."


def test_end_to_end_phase2_ingest_into_phase3_sqlite_hybrid_search(tmp_path: Path) -> None:
    """Verify Phase 2 PDF ingestion writes cleanly into Phase 3 SQLiteRAGStore for hybrid search."""
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "rag.db"

    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 72), "Informed Search: A*", fontsize=20)
    p1.insert_text(
        (72, 120),
        "A* search combines path cost g(n) with an admissible heuristic h(n).",
        fontsize=11,
    )
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 72), "Adversarial Search: Minimax", fontsize=20)
    p2.insert_text(
        (72, 120),
        "Alpha-beta pruning eliminates branches that cannot affect the minimax decision.",
        fontsize=11,
    )
    doc.save(pdf_dir / "Lecture_03_Search.pdf")
    doc.close()

    settings = Settings(_env_file=None, pdf_dir=pdf_dir, db_path=db_path, top_k=2)
    embedder = _KeywordTopicEmbedder()

    with SQLiteRAGStore(db_path) as store:
        summary = ingest_directory(pdf_dir, store, embedder, settings)
        assert summary.added == 1
        assert summary.total_chunks == 2

        docs = store.list_documents()
        assert len(docs) == 1
        assert docs[0].filename == "Lecture_03_Search.pdf"
        assert docs[0].page_count == 2

        retriever = HybridRetriever(store=store, embedder=embedder, settings=settings)
        hits = retriever.retrieve("admissible heuristic A*")
        assert len(hits) == 2
        assert hits[0].chunk.heading == "Informed Search: A*"
        assert hits[0].chunk.page_start == 1
        assert hits[0].rrf_score > 0.0
