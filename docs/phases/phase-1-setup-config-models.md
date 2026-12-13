# Phase 1 — Project Setup, Configuration & Domain Models

## Phase Goal & Prerequisites

Establish a clean, reproducible Python 3.14 foundation with verified dependencies, environment hygiene, typed configuration, and shared Pydantic domain models used across every downstream phase.

- **Verified Environment**: `uv 0.13.8`, `cpython-3.14.10` (`requires-python = ">=3.14"` in `pyproject.toml`).
- **Outcome**: Running `uv sync` resolves all Python 3.14 wheels cleanly, `.env.example` documents every runtime setting, `src/rag/config.py` loads settings safely, and `src/rag/models.py` locks down the shared data contracts before any ingestion or API code is written.

---

## Step 1.1: Dependencies & Lockfile (`pyproject.toml` + `uv sync`)

### What
Declare all runtime and development dependencies in `pyproject.toml`, preserve the `rag` CLI script entry point (`rag = "rag:main"`), and verify dependency resolution via `uv sync`.

### Why
- **Early Python 3.14 Wheel Check**: Confirming `fastembed>=0.9.1`, `onnxruntime`, `pymupdf>=1.25.0`, and `numpy>=2.2.0` resolve cleanly on `cpython-3.14.10` right at the start prevents mid-build binary wheel surprises.
- **Zero-Server Stack**: Every chosen dependency runs inside the Python process—no external Postgres, Redis, or vector database server is required during development or initial deployment.
- **Separated Dev Dependencies**: Keeping `pytest`, `pytest-asyncio`, and `httpx` inside the `dev` dependency group keeps production installs lean while supporting full offline API and unit testing.

### How to Implement
1. **Runtime dependencies** in `[project].dependencies`:
   - `anthropic>=2.12.0` — Claude Sonnet (native Citations API) and Claude Haiku (multi-turn query rewriting).
   - `python-dotenv>=1.2.4` — loads `.env` variables during local runs.
   - `pymupdf>=1.25.0` — fast digital PDF parsing with reading-order text blocks and font-size inspection.
   - `fastembed>=0.9.1` — local ONNX CPU embeddings (`BAAI/bge-small-en-v1.5`) with Python 3.14 compatibility.
   - `numpy>=2.2.0` — sub-millisecond vectorized cosine similarity over stored `float32` chunk matrices.
   - `fastapi>=0.115.0` and `uvicorn[standard]>=0.34.0` — decoupled REST API backend and ASGI server ready for both the built-in UI and future website embedding.
   - `pydantic>=2.10.0` and `pydantic-settings>=2.7.0` — strict data contracts and typed `.env` configuration loading.
   - `rich>=13.9.0` — formatted terminal tables and citation output for `uv run rag` commands.
2. **Development dependencies** in `[dependency-groups].dev`: `pytest>=8.3.0`, `pytest-asyncio>=0.25.0`, and `httpx>=0.28.0` (needed by FastAPI's `TestClient`).
3. **Lock & install**: Run `uv sync` immediately after updating `pyproject.toml` to create `.venv` and `uv.lock` on Python 3.14.

---

## Step 1.2: Environment Template, Git Hygiene & Root Cleanup

### What
Create `.env.example`, update `.gitignore`, add `data/pdfs/.gitkeep`, and remove the unused 0-byte `start.py` at the repository root.

### Why
- **Secret Safety**: `.env` holds your real `ANTHROPIC_API_KEY` and must stay untracked, while `.env.example` provides a documented template for collaborators or future server deployments.
- **Database Hygiene**: `data/rag.db` and SQLite Write-Ahead Logging sidecars (`data/rag.db-wal`, `data/rag.db-shm`) are derived from `data/pdfs/` and mutate on every chat turn, so excluding them prevents binary merge conflicts.
- **Single Entrypoint**: Replacing an empty `start.py` with `uv run rag <command>` keeps project invocation consistent.

### How to Implement
1. **`.env.example` variables**:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `ANTHROPIC_API_KEY` | `your-api-key-here` | Required only for live Q&A and query rewriting (`rag ingest` and `rag status` work without it) |
| `CLAUDE_MODEL` | `claude-sonnet-5-5` | Primary model for citation-grounded answers and fallback explanations |
| `CLAUDE_REWRITE_MODEL` | `claude-haiku-5-5` | Fast, low-cost model used on follow-up turns to rewrite standalone queries |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local ONNX embedding model (~67 MB downloaded once on first run) |
| `PDF_DIR` | `data/pdfs` | Directory where you drop AI module lecture PDFs |
| `DB_PATH` | `data/rag.db` | SQLite database storing documents, chunks, FTS5 index, vectors, and chat turns |
| `TOP_K` | `6` | Number of fused chunks passed to Claude as citation-enabled documents |
| `MIN_RELEVANCE_SCORE` | `0.40` | Minimum cosine similarity required to treat notes as relevant before falling back |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins for FastAPI CORS (narrow to your site domain later) |

2. **`.gitignore` entries**: Ignore `.env`, `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `data/rag.db`, `data/rag.db-wal`, `data/rag.db-shm`, and `.fastembed_cache/`.
3. **Directory & cleanup**: Create `data/pdfs/.gitkeep` so the empty drop folder is tracked in Git, and remove `start.py`.

---

## Step 1.3: Typed Configuration (`src/rag/config.py`)

### What
Implement `Settings(BaseSettings)` using `pydantic-settings` and a cached `get_settings()` factory so configuration is parsed once per process.

### Why
- **Fail-Fast Typing, Deferred Key Check**: `pydantic-settings` validates numeric bounds (such as `TOP_K` between 1 and 20, `MIN_RELEVANCE_SCORE` between `0.0` and `1.0`, and `chunk_size_chars`) at startup, while deferring the non-empty `ANTHROPIC_API_KEY` check to `require_api_key()` so offline commands (`rag ingest`, `rag status`) never fail if no key is set yet.
- **Flexible CORS Parsing**: A `NoDecode` field validator splits comma-separated strings (e.g., `http://localhost:3000,https://course.uni.edu`) into a list of origins automatically, making `.env` setup easy when you embed the widget later.

### How to Implement
1. Subclass `BaseSettings` with `SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")`.
2. Define typed fields with defaults matching `.env.example`, plus chunking (`chunk_size_chars=1800`, `chunk_overlap_chars=250`), candidate limits (`dense_candidates=20`, `bm25_candidates=20`, `rrf_k=60`), and `max_history_turns=6`.
3. Add a `before` field validator on `cors_origins` that accepts either a `list[str]` or a comma-separated string, trimming whitespace and defaulting to `["*"]` if empty.
4. Implement `require_api_key()` to strip and validate `anthropic_api_key`, raising a clear `ValueError` instructing the user to set it in `.env`.
5. Decorate `get_settings()` with `@lru_cache(maxsize=1)` so `.env` is read once per process.

---

## Step 1.4: Shared Domain Models (`src/rag/models.py`)

### What
Define strict Pydantic v2 models representing every entity flowing between ingestion, retrieval, generation, CLI, and FastAPI endpoints.

### Why
- **Single Source of Truth**: Sharing identical schemas across `service.py` and FastAPI responses generates accurate OpenAPI docs (`/docs`) automatically and guarantees no contract drift when your future website calls `/api/chat`.
- **Explicit Grounding State**: Using a strict `Literal["notes", "partial", "general_fallback"]` field prevents the UI from guessing whether an answer came from your course notes or general AI knowledge.

### How to Implement

| Model | Key Fields | Role in Pipeline |
| :--- | :--- | :--- |
| `ParsedPage` | `page_number` (`>=1`), `text`, `heading` | Output of `pdf_parser.py` per non-empty PDF page |
| `ChunkRecord` | `id`, `doc_id`, `filename`, `doc_title`, `chunk_index`, `page_start`, `page_end`, `heading`, `content` | Contiguous chunk stored in SQLite and passed to Citations API |
| `RetrievedChunk` | `chunk`, `rrf_score`, `dense_score`, `bm25_rank` | Candidate returned by `HybridRetriever`; `dense_score` drives the grounding gate |
| `CitationItem` | `index`, `filename`, `doc_title`, `page_start`, `page_end`, `heading`, `cited_text`, `excerpt` | Deduplicated citation mapped to an inline `[N]` badge and UI source card |
| `ChatTurn` | `role` (`user`/`assistant`), `content` | Single historical turn stored in `chat_messages` |
| `AnswerResponse` | `session_id`, `answer`, `grounding`, `rewritten_query`, `citations`, `sources_considered` | Complete response returned by `RAGService.answer()` and `POST /api/chat` |
| `DocumentInfo` | `id`, `filename`, `title`, `page_count`, `chunk_count`, `ingested_at` | Summary row for `rag status` and `GET /api/documents` |
| `IngestSummary` | `added`, `updated`, `skipped`, `removed`, `total_chunks`, `elapsed_seconds` | Report returned after incremental PDF folder sync |

---

## Phase 1 Verification Checklist

1. Run `uv sync` and confirm it exits with status `0` and resolves all packages cleanly on `cpython-3.14.10`.
2. Run a quick Python import smoke test via `uv run python` to instantiate `get_settings()` and validate `AnswerResponse`, `CitationItem`, and `ChunkRecord` import without errors.
