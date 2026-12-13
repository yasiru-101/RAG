# Phase 3 — Local Embeddings & Hybrid SQLite (FTS5 + NumPy) Store

## Phase Goal & Prerequisites

Index and retrieve lecture chunks locally with zero embedding API fees and sub-millisecond search latency by pairing **FastEmbed (`BAAI/bge-small-en-v1.5`)** with **SQLite FTS5 + NumPy** hybrid search and Reciprocal Rank Fusion (RRF).

- **Prerequisite**: Phase 1 (`Settings`, `ChunkRecord`, `RetrievedChunk`, `DocumentInfo`).
- **Outcome**: `src/rag/retrieval/embeddings.py`, `store.py`, and `hybrid.py` store L2-normalized `float32` vectors and FTS5 keyword indices inside a single portable `data/rag.db` file and return ranked, relevance-scored candidates.

---

## Step 3.1: Local Embedding Abstraction (`src/rag/retrieval/embeddings.py`)

### What
Define an `Embedder` protocol and implement `FastEmbedder` wrapping `BAAI/bge-small-en-v1.5` (384-dimensional, L2-normalized `float32` vectors), prepending the standard BGE retrieval instruction to queries.

### Why
- **Single API Key & \$0 Embedding Cost**: Running `BAAI/bge-small-en-v1.5` locally via ONNX Runtime uses ~67 MB disk space (downloaded once), needs no GPU, and costs \$0 regardless of how many PDFs or student questions you process.
- **Testability via `Protocol`**: Exposing an `Embedder` protocol (`embed_documents` and `embed_query`) lets automated tests inject a fast, deterministic offline fake embedder without downloading model weights.
- **L2 Normalization + BGE Query Prefix**: Normalizing every vector at embed time turns cosine similarity into a single dot product (`matrix @ query_vec`), and BGE models achieve noticeably higher retrieval recall when search queries use their trained instruction prefix (`"Represent this sentence for searching relevant passages: "`).

### How to Implement
1. **Define `Embedder(Protocol)`**: Specify `embed_documents(texts: list[str]) -> np.ndarray` and `embed_query(query: str) -> np.ndarray`.
2. **Helper `_l2_normalize(vectors)`**: Compute row-wise L2 norms (`np.linalg.norm`), guard zero-norm rows with `1.0` to avoid division-by-zero, and return `float32` unit vectors.
3. **Implement `FastEmbedder`**:
   - Store `model_name` and keep `self._model = None` so heavy ONNX weights are lazy-loaded only on the first real embed call.
   - In `embed_documents(texts)`: handle empty input cleanly, pass `texts` through `fastembed.TextEmbedding.embed()`, cast to `np.float32`, and L2-normalize.
   - In `embed_query(query)`: prepend `"Represent this sentence for searching relevant passages: "` whenever `"bge-"` appears in `model_name`, embed the single query, L2-normalize, and return the 1D vector.

---

## Step 3.2: SQLite Schema, Triggers & Vector Cache (`src/rag/retrieval/store.py`)

### What
Build `SQLiteRAGStore` to manage four tables (`documents`, `chunks`, `chunks_fts`, `chat_messages`), FTS5 synchronization triggers, an in-memory NumPy dense-vector cache, and sanitized FTS5 BM25 search.

### Why
- **Zero Operational Overhead**: A full university module typically has 500–10,000 chunks (`10,000 × 384 × 4 bytes ≈ 15 MB`). Vectorized NumPy dot product over an in-memory matrix searches the entire course in `<1 ms`—simpler and faster than running a separate vector DB server.
- **ACID Sync**: `ON DELETE CASCADE` combined with SQLite `AFTER INSERT` and `AFTER DELETE` triggers guarantees `chunks` and `chunks_fts` stay strictly synchronized whenever a PDF is updated or deleted.
- **Critical Pitfall — FTS5 Query Syntax Crashes**: Student AI questions frequently include `*`, `-`, `(`, `)`, `|`, or uppercase `AND`/`OR`/`NOT` (e.g., *"What is A\*?"*, *"alpha-beta pruning"*, *"P(A|B)"*). Passing raw strings to `chunks_fts MATCH ?` throws `sqlite3.OperationalError`. Sanitizing queries into quoted `OR`-joined tokens prevents syntax crashes completely.

### How to Implement
1. **SQLite connection & pragmas**: Open `sqlite3.connect(db_path, check_same_thread=False)` guarded by a `threading.RLock` so FastAPI worker threads share one connection safely. Enable `PRAGMA foreign_keys = ON` and `PRAGMA journal_mode = WAL` for concurrent reads.
2. **Database tables & triggers**:
   - `documents`: `id`, unique `filename`, `title`, `sha256`, `page_count`, `chunk_count`, `ingested_at`.
   - `chunks`: `id`, `doc_id` (`REFERENCES documents(id) ON DELETE CASCADE`), `chunk_index`, `page_start`, `page_end`, `heading`, `content`, `embedding` (`BLOB` of raw `float32` bytes).
   - `chunks_fts`: external-content `FTS5` virtual table indexing `heading` and `content` using `tokenize='porter unicode61'`, kept in sync automatically via `AFTER INSERT` (`chunks_ai`) and `AFTER DELETE` (`chunks_ad`) triggers.
   - `chat_messages`: `id`, `session_id`, `role` (`'user'` / `'assistant'`), `content`, `created_at`, plus an index on `(session_id, id)`.
3. **Document CRUD & atomic upsert (`upsert_document`)**: Inside one `with self._conn:` transaction, delete any prior `documents` row for `filename` (cascading old chunks + FTS5 entries), insert the new `documents` row, batch-insert all `chunks` with `.tobytes()` embeddings via `executemany`, and increment `self._write_version`.
4. **In-memory vector cache & dense search (`search_dense`)**:
   - Cache `(chunk_ids, float32_matrix)` in RAM and refresh only when `self._cache_version != self._write_version`.
   - Multiply `matrix @ query_vec`, use `np.argpartition` to select the top `limit` candidates without a full sort, and return `(chunk_id, cosine_score)` sorted descending.
5. **Sanitized FTS5 BM25 search (`sanitize_fts_query` & `search_bm25`)**:
   - Extract `[A-Za-z0-9_]+` tokens via regex, deduplicate case-insensitively, drop stray 1-character noise **except** `'a'` (so `A*` keeps `"a"`) and `'q'` (so `Q-learning` keeps `"q"`), wrap each token in double quotes (neutralizing `AND`/`OR`/`NOT`), and join with `" OR "`.
   - Query `chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) ASC LIMIT ?`.
6. **Chunk hydration & session memory**: Implement `fetch_chunks_by_ids` (joining `documents` to populate `filename` and `doc_title`), `get_history(session_id, max_turns)` (returning the latest `max_turns * 2` rows in chronological order), `append_turn(session_id, question, answer)`, and `clear_session(session_id)`.

---

## Step 3.3: Hybrid Search & Reciprocal Rank Fusion (`src/rag/retrieval/hybrid.py`)

### What
Implement `HybridRetriever.retrieve(query, top_k)` to run dense cosine search and sanitized FTS5 BM25 search in parallel, fuse their candidate rankings via Reciprocal Rank Fusion (RRF), and return hydrated `RetrievedChunk` objects.

### Why
- **Complementary Signals**: Dense embeddings match conceptual paraphrases (*"admissible estimate"* ↔ *"never overestimates true cost to goal"*), while BM25 guarantees exact matches on AI acronyms and algorithm names (`A*`, `CSP`, `MDP`, `Bellman`).
- **Scale-Free Ranking**: Cosine scores live in `[-1, 1]` while SQLite BM25 scores are negative unbounded floats. RRF fuses pure rank positions (`1 / (k + rank)` with `k = 60`), combining both signals reliably without brittle score normalization.

### How to Implement
1. **Dense pass**: Embed `query` via `embedder.embed_query(query)` and fetch top `dense_candidates` (`20`) `(chunk_id, dense_score)` pairs. Return `[]` immediately if the index is empty.
2. **BM25 pass**: Fetch top `bm25_candidates` (`20`) chunk IDs from `store.search_bm25(query)`.
3. **RRF fusion**: Build rank maps (`1`-based) for dense and BM25 lists. Over the union of candidate chunk IDs, compute `rrf_score = (1 / (60 + dense_rank) if present) + (1 / (60 + bm25_rank) if present)`.
4. **Hydrate top-`K`**: Sort candidate IDs descending by `rrf_score`, slice top `K` (`6`), hydrate full `ChunkRecord` objects in one SQL query via `fetch_chunks_by_ids`, and wrap each in `RetrievedChunk`—preserving `dense_score` (defaulting to `0.0` if matched only via BM25) for Phase 4's grounding gate.

---

## Phase 3 Verification Checklist

Create `tests/test_retrieval.py` using a temporary SQLite DB and deterministic keyword-bucket fake embedder, then run `uv run pytest tests/test_retrieval.py -v`:

1. **Dense Search Accuracy**: Verify querying an algorithm concept ranks the matching chunk first with expected cosine similarity.
2. **FTS5 Special-Character Safety**: Verify queries `"What is A* search?"`, `"alpha-beta pruning"`, `"P(A|B) AND NOT OR"`, and `"O(n^2)"` execute cleanly without raising `sqlite3.OperationalError`.
3. **Hybrid RRF Boost**: Verify a chunk appearing near the top of *both* dense and BM25 lists outranks a chunk appearing in only one list.
4. **Cascade & Trigger Sync**: Verify deleting a document removes its rows from both `chunks` and `chunks_fts` (subsequent BM25 searches return empty).
