# Project Build Journal (VLOG) — University AI Module RAG Chatbot

## About This Journal

This is the plain-English, step-by-step build diary for our **University AI Module RAG (Retrieval-Augmented Generation) Application**. Its goal is simple: anyone reading this file—even without looking at raw source code—should be able to understand every decision we made, every file we created, every problem we bumped into, and recreate the exact same project from scratch.

### What We Are Building
- **Goal**: A fast, accurate Q&A chatbot to help teach and revise a university Artificial Intelligence module, backed by our own digital PDF lecture notes and slides.
- **How It Answers**: When someone asks a question, the system searches the uploaded lecture PDFs, picks the most relevant passages, and asks Anthropic's **Claude** to answer using those exact passages—attaching clickable `[1]`, `[2]` citations pointing to the exact filename, page number, and quoted text.
- **Notes-First Safety**: If a topic is **not** covered in the lecture notes, the chatbot warns the user clearly (*"Not in your lecture notes"*) before giving a short general AI explanation, so students never confuse outside material with official course notes.
- **Built for Today & Tomorrow**: Right now it runs as a standalone web chatbot (plus a terminal tool) powered by a **FastAPI** backend. Later, when we build a full course website, we can plug a chat widget straight into that same backend without rewriting the core engine.

### How to Read This File
Each **Chapter** corresponds to one **Phase** of the build. Inside every chapter, you will find:
1. The starting point and key decisions for that phase.
2. A plain-English walkthrough of every step to recreate it.
3. An honest log of **Accidents, Errors & Difficulties** we hit along the way and how we solved them.

---

## Chapter 1: Phase 1 — Project Foundation, Settings & Data Blueprints

### Starting Point & Core Design Choices

We started with an almost empty Python project managed by `uv` on **Python 3.14 (`cpython-3.14.10`)**. Before writing any application code, the repo only contained a minimal `pyproject.toml`, an empty `.env`, a 1-line `.gitignore`, an empty `README.md`, a tiny placeholder package in `src/rag/__init__.py`, and an empty `start.py` file.

Before building Phase 1, we locked in six foundational design decisions:
- **Experience**: A direct, fast Q&A knowledge assistant with exact `[Document, p. X]` citations (rather than a slow open-ended tutor).
- **Architecture**: A decoupled core Python package (`src/rag/`) + a FastAPI REST API + a lightweight built-in web chat UI, making it effortless to embed into a future course website.
- **Source Material**: Digital typed PDFs (exported from Word, LaTeX, PowerPoint, or Notion), meaning clean extractable text without heavy OCR.
- **AI & Search Stack**: **Claude Sonnet (`claude-sonnet-5-5`)** for citation-grounded answers, **Claude Haiku (`claude-haiku-5-5`)** for rewriting multi-turn follow-up questions, and **FastEmbed (`BAAI/bge-small-en-v1.5`)** running locally on CPU for free embeddings—meaning only **one API key** (`ANTHROPIC_API_KEY`) is needed and embedding costs are \$0.
- **Grounding Policy**: Notes-first with an explicit fallback warning when a topic isn't in the notes.
- **Ingestion & Memory**: Drop PDFs into `data/pdfs/` and sync incrementally via a CLI command, plus multi-turn chat memory so follow-ups like *"give me an example of that"* work naturally.

---

### Step-by-Step Guide (How to Recreate Phase 1)

#### 1. Setting Up Project Rules & Phase Blueprints
Before touching dependencies or code, we created clear guardrails and planning guides:
- **`AGENTS.md`**: Placed at the project root so the AI assistant automatically reads it on every turn. It currently enforces two rules:
  1. Every code block, config file, script, and test must include meaningful comments explaining *why* it exists and what edge cases it protects.
  2. This `VLOG.md` must be updated in plain English after every piece of work, phase, or error fix.
- **`docs/phases/`**: Created five plain-English design guides (`phase-1-setup-config-models.md` through `phase-5-service-cli-api-ui.md`) mapping out the entire build before writing implementation code.

#### 2. Choosing and Installing Our Tools (`pyproject.toml` & `uv sync`)
We updated `pyproject.toml` (keeping `requires-python = ">=3.14"` and the `rag` CLI script entrypoint) to declare all libraries our chatbot needs:
- **Anthropic SDK (`anthropic`)**: Talks to Claude Sonnet for grounded answers with native citations, and Claude Haiku for query rewriting.
- **Dotenv (`python-dotenv`)**: Loads local settings from `.env`.
- **PyMuPDF (`pymupdf`)**: Reads digital lecture PDFs quickly while preserving page numbers, reading order, and font sizes (so we can detect slide titles and headings later).
- **FastEmbed (`fastembed`)**: Runs the `BAAI/bge-small-en-v1.5` embedding model locally on CPU with Python 3.14 support.
- **NumPy (`numpy`)**: Computes fast cosine similarity across stored lecture-chunk vectors in under a millisecond.
- **FastAPI (`fastapi`) & Uvicorn (`uvicorn[standard]`)**: Serves the REST API and web chat UI cleanly.
- **Pydantic (`pydantic`) & Pydantic Settings (`pydantic-settings`)**: Enforces strict data shapes and validates `.env` configuration.
- **Rich (`rich`)**: Renders clean summary tables and colored citation previews in the terminal.
- **Development-only test tools (`pytest`, `pytest-asyncio`, `httpx`)**: Lets us run fast, completely offline automated tests without spending API credits.

After editing `pyproject.toml`, we synchronized the environment with `uv sync` (creating `uv.lock` and installing 65 packages into `.venv`—see the Errors section below for the snag we hit and fixed during this step).

#### 3. Tidying the Workspace & Protecting Secrets
- **Created `.env.example`**: A safe, shareable template listing every configuration knob without exposing real secrets:
  - `ANTHROPIC_API_KEY`: Your Anthropic API key (only needed when asking live questions, not for indexing PDFs).
  - `CLAUDE_MODEL` (`claude-sonnet-4-5) and `CLAUDE_REWRITE_MODEL` (`claude-haiku-4-6').
  - `EMBEDDING_MODEL` (`BAAI/bge-small-en-v1.5`).
  - `PDF_DIR` (`data/pdfs`) and `DB_PATH` (`data/rag.db`).
  - `TOP_K` (`6` retrieved chunks per question) and `MIN_RELEVANCE_SCORE` (`0.40` similarity cutoff before falling back to general AI knowledge).
  - `CORS_ORIGINS` (`*` for local development; later narrowed to your course website domain).
- **Updated `.gitignore`**: Expanded it beyond `.env` to ignore `.venv/`, Python cache folders, pytest cache, generated SQLite database files (`data/rag.db`, `data/rag.db-wal`, `data/rag.db-shm`), and `.fastembed_cache/`.
- **Created `data/pdfs/.gitkeep`**: Ensures the empty `data/pdfs/` folder exists in Git so anyone cloning the repo knows right where to drop lecture PDFs.
- **Deleted `start.py`**: Removed the unused empty `start.py` file at the root so `uv run rag` stays the single clean way to operate the app.

#### 4. Building the Central Settings Loader (`src/rag/config.py`)
Instead of reading environment variables piecemeal across files, we built one central `Settings` class backed by `pydantic-settings`:
- **Safe numeric guardrails**: Validates bounds on settings like `top_k` (1–20), `min_relevance_score` (0.0–1.0), and chunk sizes, and enforces that chunk overlap is always strictly smaller than chunk size so text splitters can never get stuck in an infinite loop.
- **Friendly website allowlist parsing**: Automatically splits comma-separated `CORS_ORIGINS` text from `.env` (trimming spaces and falling back to `*` if blank) into a clean list of allowed origins.
- **Deferred API key check (`require_api_key`)**: Does *not* crash at startup if `ANTHROPIC_API_KEY` is missing—only checks when a live Claude call is actually requested. That way, offline tasks like `rag ingest`, `rag status`, and unit tests work with no API key.
- **Single-read caching (`get_settings`)**: Caches the settings object in memory so `.env` is only read once per process.

#### 5. Defining Our 8 Shared Data Blueprints (`src/rag/models.py`)
We defined eight strict Pydantic v2 models that act as the common language between PDF parsing, search, Claude generation, CLI commands, and FastAPI endpoints:
- **`ParsedPage`**: One extracted PDF page (1-based page number, cleaned text, and optional detected heading).
- **`ChunkRecord`**: A slice of lecture text linked to its source document, sequential chunk index, inclusive `page_start`–`page_end` span, and heading. Includes a check guaranteeing `page_end` is never smaller than `page_start`.
- **`RetrievedChunk`**: A search candidate pairing a `ChunkRecord` with its combined hybrid rank score (`rrf_score`), raw semantic similarity (`dense_score`), and keyword rank (`bm25_rank`).
- **`CitationItem`**: One deduplicated `[1]`, `[2]` citation item storing the exact filename, page range, heading, verified quoted span (`cited_text`), and surrounding `excerpt`. Also enforces `page_end >= page_start`.
- **`ChatTurn`**: One message in conversation history, restricted strictly to `"user"` or `"assistant"`.
- **`AnswerResponse`**: The complete response returned to the UI or website widget (`session_id`, formatted `answer`, strict `grounding` status of `"notes"`, `"partial"`, or `"general_fallback"`, optional `rewritten_query`, list of `CitationItem`s, and `sources_considered` count).
- **`DocumentInfo`**: Summary metadata for an indexed PDF (ID, filename, title, page count, chunk count, ingestion timestamp).
- **`IngestSummary`**: Counts of added, updated, skipped, and removed PDFs plus total chunks and elapsed time after running ingestion.

#### 6. Writing and Running Offline Verification Tests (`tests/test_config_and_models.py`)
We wrote 6 offline unit tests to prove Phase 1 works reliably before moving on:
- Verifying default settings load cleanly without reading a developer's local `.env`.
- Verifying comma-separated, whitespace-only, and list-style `CORS_ORIGINS` values parse properly.
- Verifying invalid bounds (like `top_k=0` or `chunk_overlap_chars >= chunk_size_chars`) are rejected.
- Verifying `require_api_key()` rejects empty/blank keys and trims whitespace around valid keys.
- Verifying `get_settings()` caches the same settings instance.
- Verifying all 8 domain models instantiate properly and reject inverted page spans (`page_end < page_start`), invalid chat roles, and unknown grounding labels.

All **6 tests passed in 0.42 seconds**, and an import smoke check confirmed `Settings` and the domain models load cleanly on Python 3.14.

---

### Accidents, Errors & Difficulties Encountered (Phase 1)

1. **First `uv sync` Blocked by Offline Sandbox**
   - *What happened*: Running `uv sync` inside the restricted sandbox failed with a DNS lookup error (`Temporary failure in name resolution`) when trying to contact PyPI for `fastembed`.
   - *Why*: The default sandbox blocks outbound internet access.
   - *How we fixed it*: Re-ran `uv sync` outside the network sandbox so it could download the Python 3.14 wheels (including the 65.8 MiB PyMuPDF wheel, which took around 9 minutes in total).

2. **Local `.venv` Remained Empty After Network `uv sync` Finished**
   - *What happened*: Even though the unsandboxed `uv sync` reported exit code 0 and downloaded all wheels into the global cache (`~/.cache/uv`), running `pytest` and Python inside the project immediately afterward failed with `No such file or directory` for `.venv/bin/pytest` and `ModuleNotFoundError: No module named 'rag'`. Inspecting `.venv/lib/python3.14/site-packages` showed it was completely empty.
   - *Why*: Earlier, the failed sandboxed `uv sync` had created an empty `.venv` folder, and the subsequent unsandboxed run populated the shared `uv` cache (`~/.cache/uv`) without linking those packages into the workspace's local `.venv` (and hadn't written `uv.lock` to the workspace).
   - *How we fixed it*: Ran `uv sync --offline` inside the sandbox. Because every package was already cached locally in `~/.cache/uv`, `uv` resolved all 68 dependencies in 59 milliseconds, installed all 65 packages into `.venv` in 5.27 seconds, and generated `uv.lock`. After that, `uv run --offline pytest` and `uv run --offline python` worked immediately.
   - *Takeaway for anyone recreating this*: When running inside an offline environment after packages are cached, use `uv sync --offline` and `uv run --offline ...` so `uv` doesn't try to contact PyPI on every run.

3. **Minor `pytest-asyncio` Deprecation Warning**
   - *What happened*: Running `pytest` printed a `PytestDeprecationWarning` stating that `asyncio_default_fixture_loop_scope` is unset.
   - *Why*: `pytest-asyncio` 1.5.0 emits this notice when `pyproject.toml` does not explicitly specify a default event-loop scope.
   - *Status*: Harmless—all 6 tests still passed cleanly. We can add `asyncio_default_fixture_loop_scope = "function"` to `pyproject.toml` later when we introduce async tests.

---

### Phase 1 Status
- **Status**: Complete and verified (6/6 tests passing).

---

## Chapter 2: Phase 2 — PDF Parsing, Structure-Aware Chunking & Incremental Ingestion

### Starting Point & Goal

With our settings and shared data blueprints ready from Phase 1, Phase 2 turns raw lecture PDFs sitting in `data/pdfs/` into clean, page-numbered, section-labeled text chunks and keeps them in sync automatically as new notes are added or edited across the semester.

Instead of wiring directly into Phase 3's SQLite database and embedding model (which don't exist yet), we designed Phase 2 around lightweight interface contracts ("protocols") for storing and embedding chunks. That keeps the ingestion pipeline modular, testable on its own today, and plug-and-play when Phase 3 arrives.

---

### Step-by-Step Guide (How to Recreate Phase 2)

#### 1. Creating the Ingestion Package (`src/rag/ingestion/__init__.py`)
We created the `src/rag/ingestion/` subpackage and exposed its public functions and interface protocols (`derive_doc_title`, `parse_pdf`, `chunk_pages`, `format_for_embedding`, `DocumentEmbedder`, `DocumentStore`, and `ingest_directory`) so later phases can import them cleanly from one place.

#### 2. Reading Digital PDFs & Detecting Slide Headings (`src/rag/ingestion/pdf_parser.py`)
Lecture slides and typed notes have visual structure (big titles, smaller bullet points, page numbers, and occasional hyphenated words wrapped across lines). We built a two-pass PDF reader powered by PyMuPDF (`pymupdf`) to preserve that structure:
- **Choosing a clean document title (`derive_doc_title`)**: Many PDFs exported from PowerPoint, Word, or LaTeX carry unhelpful internal titles like `"Microsoft Word"`, `"PowerPoint Presentation"`, or `"Untitled"`. Our parser checks the PDF metadata title first and ignores those generic placeholders, falling back to a readable version of the filename (for example, turning `Week03_Informed_Search` into `"Week03 Informed Search"`).
- **Reading order & font-size detection (Pass 1)**: We walk every 1-based page (`1, 2, 3...`) using PyMuPDF's sorted text dictionary (`sort=True`), which keeps multi-column slide text boxes in top-to-bottom, left-to-right reading order while skipping pure image blocks. We preserve text block boundaries (so paragraphs stay separated) and measure each line's dominant font size weighted by character count (so tiny punctuation marks don't skew the font size).
- **Finding and carrying forward headings (Pass 2)**: Using the median font size across the entire document as the body-text baseline, any short line (`3` to `120` characters, not a lone page number) that is at least `18%` larger than body text is recognized as a slide title or section heading. Whenever a page continues a topic from the previous page without repeating its title, the parser carries the last detected heading forward so continuation pages keep their section label.
- **Fixing line-wrap hyphens (`_repair_hyphenation_and_whitespace`)**: Academic PDFs often split words at the right margin (such as `"admis-"` followed by a newline and `"sible"`). We automatically stitch those wrapped words back into `"admissible"`, while leaving real compound terms on the same line (like `"alpha-beta"`) untouched, and collapse excessive blank lines.

#### 3. Splitting Notes into Structure-Aware Chunks (`src/rag/ingestion/chunker.py`)
AI models and search engines work best on focused passages rather than whole 40-page PDFs, so we split extracted pages into overlapping chunks (targeting ~1,800 characters with a 250-character overlap):
- **Respecting natural boundaries**: If a single paragraph is larger than the target size, we split along natural boundaries in priority order: blank lines first, then single line breaks, then sentence endings (`.`, `?`, `!` while keeping the punctuation mark attached), then spaces, and only slice mid-word as a last resort for unbroken strings like long URLs.
- **Tracking exact page spans across page breaks**: Rather than chopping page by page in isolation—which would cut an algorithm explanation in half at a page boundary—we feed paragraph segments stamped with their 1-based page number into a sliding buffer. Each emitted `ChunkRecord` records both `page_start` and `page_end`, so cross-page explanations cite accurately (for example, `pp. 1–2`).
- **Clean section flushes**: Whenever the section heading changes, the chunker flushes the buffer with **zero overlap** so text from an earlier topic never leaks into a new section's chunk. Within the same section, it keeps a trailing overlap window up to 250 characters (never repeating an entire oversized buffer) so ideas flow smoothly across chunks.
- **Adding slide context only where embeddings see it (`format_for_embedding`)**: Lecture slides often have short bullets like *"Time complexity: O(ed^3)"* without repeating the topic name. Before generating embeddings, we prepend `"Document: <title>"` and `"Section: <heading>"` to the text given to the embedding model—while keeping the stored chunk text clean for students and Claude's citation quotes.

#### 4. Syncing the PDF Folder Incrementally (`src/rag/ingestion/pipeline.py`)
As new lecture slides are added over a semester, re-indexing every PDF from scratch would waste time. We built `ingest_directory` around SHA-256 content fingerprinting:
- **Folder discovery**: Recursively finds all PDFs inside `data/pdfs/` (including nested folders like `week01/`) and identifies each file by its relative path.
- **Detecting deletions**: Compares files on disk against the database's stored list; any PDF removed from disk is deleted from the index so students never get citations to deleted slides.
- **Skipping unchanged files**: Computes a streaming SHA-256 fingerprint for each PDF in 64 KB blocks. If the fingerprint matches what is already stored (and `--force` wasn't requested), the file is skipped immediately.
- **Updating new or modified files**: Only new or changed PDFs are parsed, chunked, formatted with context headers, batch-embedded, and atomically replaced in the store. Blank/scanned PDFs with no extractable text layer are skipped safely without corrupting the index (and if a previously readable PDF becomes blank, its stale entries are removed).

#### 5. Writing and Running Offline Verification Tests (`tests/test_ingestion.py`)
We added 6 new offline tests that dynamically generate synthetic multi-page AI lecture PDFs on the fly using PyMuPDF (using lightweight in-memory test doubles for the store and embedder) to verify:
- Metadata title filtering vs. filename fallback.
- Two-pass heading detection, continuation carry-forward onto Page 2, soft hyphen repair (`admissible`), and compound term preservation (`alpha-beta`).
- Cross-page chunking (`page_start` to `page_end`), overlap within the same section, and clean zero-overlap flushing at section changes.
- Contextual embedding headers (`Document:` and `Section:`) leaving stored chunk text untouched.
- Full incremental sync lifecycle: adding 2 PDFs (including one in a `week01/` subfolder), skipping both when unchanged, updating only 1 when modified, forcing re-index of both, and removing 1 when deleted from disk.
- Graceful handling of blank/textless PDFs.

Running `uv run --offline pytest -v` ran all **12 tests** (6 from Phase 1 + 6 from Phase 2), and **all 12 passed in 1.31 seconds**.

---

### Accidents, Errors & Difficulties Encountered (Phase 2)

1. **`PyMuPDF 2.2` Deprecation Warning on `import fitz`**
   - *What happened*: Before writing the PDF parser, we ran a quick verification check on the installed `pymupdf==2.2` package and noticed Python emitted a `FutureWarning` stating that `The fitz API is deprecated and will be removed in future. Use import pymupdf instead.` Also, `pymupdf` and `fitz` are no longer identical module objects in version 2.2.
   - *Why*: Modern PyMuPDF is migrating users away from its legacy `fitz` module alias toward `import pymupdf`.
   - *How we fixed it*: Instead of using `import fitz` (as originally sketched in early planning notes), we used `import pymupdf` consistently across `src/rag/ingestion/pdf_parser.py` and `tests/test_ingestion.py`, resulting in zero deprecation warnings from PyMuPDF during tests.

2. **Keeping Chunk Overlap From Re-Emitting Single Oversized Segments**
   - *What happened (design edge case caught during chunker implementation)*: If a single segment is larger than `chunk_overlap_chars` (for instance, a 300-character paragraph when overlap is 250 characters), blindly forcing at least one segment into the overlap tail would violate the overlap budget or duplicate chunks.
   - *How we fixed it*: Our overlap builder stops before adding any segment that would push `tail_chars` above `chunk_overlap_chars`, guaranteeing clean forward progress on every chunk.

3. **Preserving Sentence Punctuation When Splitting Long Paragraphs**
   - *What happened (design edge case caught during chunker implementation)*: Splitting oversized text naively on `". "` strips the period off the end of sentences.
   - *How we fixed it*: When splitting on sentence boundaries (`". "`, `"? "`, `"! "`), the splitter re-attaches the punctuation mark to the preceding sentence before re-grouping segments up to `chunk_size_chars`.

---

### Phase 2 Status
- **Status**: Complete and verified (12/12 total tests passing across Phase 1 and Phase 2).

---

## Chapter 3: Phase 3 — Local Embeddings & Hybrid SQLite (FTS5 + NumPy) Store

### Starting Point & Goal

After Phase 2 gave us clean, page-numbered chunks from our PDFs, Phase 3 builds the search engine and storage layer that powers the chatbot:
1. Convert chunk text and student questions into mathematical meaning vectors locally on our CPU using **FastEmbed (`BAAI/bge-small-en-v1.5`)** at \$0 API cost.
2. Store all documents, chunks, embeddings, keyword indexes, and multi-turn chat history inside a single portable SQLite file (`data/rag.db`).
3. Combine **semantic search** (understanding concepts and paraphrases) with **BM25 keyword search** (catching exact AI terms like `A*`, `CSP`, `MDP`, `Q-learning`, and `Bellman`) using **Reciprocal Rank Fusion (RRF)** so students get reliable top results in under a millisecond.

Why SQLite instead of running a separate vector database server? A university course module typically has a few thousand chunks (~15 MB in memory), so keeping everything in SQLite means zero extra server setup, ACID-safe updates, and one self-contained `data/rag.db` file ready to ship when we deploy the future website.

---

### Step-by-Step Guide (How to Recreate Phase 3)

#### 1. Creating the Retrieval Package (`src/rag/retrieval/__init__.py`)
We created the `src/rag/retrieval/` subpackage and exported its public building blocks (`Embedder`, `FastEmbedder`, `SQLiteRAGStore`, `sanitize_fts_query`, and `HybridRetriever`) so Phase 4 and Phase 5 can import them cleanly.

#### 2. Wrapping Local ONNX Embeddings (`src/rag/retrieval/embeddings.py`)
We defined a lightweight `Embedder` interface protocol (matching Phase 2's `DocumentEmbedder` protocol) and built `FastEmbedder`:
- **Lazy model loading**: When `FastEmbedder` is created, it does *not* load the ~67 MB ONNX model right away. It waits until the first actual embedding call (`embed_documents` or `embed_query`), keeping CLI status commands and offline tests fast.
- **Unit-length (L2) normalization**: Every output vector is scaled to unit length (`float32`, safeguarding against zero-length vectors so division by zero never creates `NaN`s). Because vectors all have length `1`, comparing cosine similarity between a question and thousands of chunks simplifies to one ultra-fast NumPy matrix multiplication.
- **BGE query instruction prefix**: The `BAAI/bge-small-en-v1.5` model retrieves significantly more accurately when search queries—and *only* search queries, not document chunks—begin with its standard instruction (`"Represent this sentence for searching relevant passages: "`). `FastEmbedder.embed_query` adds this prefix automatically whenever a `bge-` model is selected.

#### 3. Building the SQLite Database, FTS5 Index & RAM Vector Cache (`src/rag/retrieval/store.py`)
We implemented `SQLiteRAGStore` (which automatically satisfies Phase 2's `DocumentStore` protocol) with four core tables and strict synchronization safeguards:
- **Safe concurrency & cascades**: Opens SQLite with a re-entrant thread lock (`RLock`) for FastAPI worker threads, enables Write-Ahead Logging (`WAL` mode) so readers never block writes, and turns on `foreign_keys = ON` so deleting a PDF automatically cascades to remove all of its chunks.
- **Four database tables**:
  - `documents`: Stores each PDF's unique relative filename, readable title, SHA-256 hash, page count, chunk count, and ingestion timestamp.
  - `chunks`: Stores each chunk's `doc_id`, order index, `page_start` and `page_end`, `heading`, clean `content`, and raw `float32` embedding bytes (`BLOB`).
  - `chunks_fts`: A built-in SQLite FTS5 virtual table indexing `heading` and `content` with Porter stemming (`porter unicode61`). Three SQLite triggers (`AFTER INSERT`, `AFTER DELETE`, and `AFTER UPDATE`) keep `chunks_fts` strictly synchronized with `chunks` at all times—even during cascading document deletions.
  - `chat_messages`: Stores multi-turn conversation messages (`user` and `assistant`) indexed by `session_id` and insertion order, with helpers to load the latest N turns chronologically (`get_history`), save a turn atomically (`append_turn`), and wipe a session (`clear_session`).
- **Sanitizing AI notation for FTS5 (`sanitize_fts_query`)**: Raw student queries full of AI symbols like `"What is A* search?"`, `"alpha-beta pruning"`, or `"P(A|B) AND NOT OR"` would crash SQLite FTS5 with a syntax error if passed directly into a `MATCH` query. Our sanitizer extracts alphanumeric word tokens, keeps meaningful single-letter AI terms (`"a"` for `A*` and `"q"` for `Q-learning`) while dropping stray 1-character noise, wraps every token in double quotes (neutralizing FTS5 keywords like `AND`, `OR`, `NOT`, `NEAR`), and joins them with `OR`. Purely symbolic inputs safely return an empty string so BM25 gracefully returns no hits instead of crashing.
- **Hot-reloading RAM vector cache (`PRAGMA data_version`)**: On search, `SQLiteRAGStore` loads all chunk vectors into a single NumPy matrix in memory (`search_dense` uses `np.argpartition` for fast top-K selection). By tracking both our own `_write_version` counter and SQLite's built-in `PRAGMA data_version`, the cache automatically reloads if you run `uv run rag ingest` in another terminal while the web server is already running.
- **Exact cosine scoring helper (`score_chunks_dense`)**: Lets the hybrid retriever look up the real cosine similarity of any specific chunk ID in memory, even if that chunk didn't make the top dense cutoff.

#### 4. Combining Dense + BM25 Search with Reciprocal Rank Fusion (`src/rag/retrieval/hybrid.py`)
We implemented `HybridRetriever.retrieve(query, top_k)`:
1. Embeds the query once and grabs the top 20 candidates from dense cosine search (`search_dense`). If the database is empty, returns `[]` immediately.
2. Grabs the top 20 candidates from sanitized FTS5 keyword search (`search_bm25`).
3. Scores every candidate across both lists using **Reciprocal Rank Fusion** (`1 / (60 + dense_rank) + 1 / (60 + bm25_rank)`), giving chunks that rank well in *both* semantic meaning and exact keywords a strong boost without needing fragile score normalization.
4. Sorts deterministically (RRF score descending, breaking ties by dense score and chunk ID), backfills true `dense_score` via `score_chunks_dense` for any BM25-only hit that fell outside the initial dense top-20, hydrates the full `ChunkRecord`s in one SQL query, and returns `list[RetrievedChunk]`.

#### 5. Writing and Running Offline Retrieval & End-to-End Integration Tests (`tests/test_retrieval.py`)
We wrote 6 comprehensive offline tests (using a mocked `fastembed` module for wrapper tests and a deterministic AI-topic keyword embedder so tests run in half a second with no 67 MB model download):
- Lazy model loading, L2 normalization, and BGE query prefix behavior in `FastEmbedder`.
- FTS5 query sanitization on `A*`, `Q-learning`, `alpha-beta`, `P(A|B) AND NOT OR`, `O(n^2)`, and pure punctuation.
- `SQLiteRAGStore` dense ranking, safe BM25 execution on special AI notation, cross-connection cache hot-reloading via `PRAGMA data_version`, and cascading deletes clearing both `chunks` and `chunks_fts`.
- `HybridRetriever` RRF ranking boost and accurate `dense_score` backfill on BM25-only hits.
- Multi-turn `chat_messages` sliding history window and isolated `clear_session`.
- End-to-end Phase 2 → Phase 3 integration: generating a synthetic 2-page PDF via PyMuPDF, running Phase 2's `ingest_directory` directly into `SQLiteRAGStore`, and retrieving accurate page/heading results via `HybridRetriever`.

All **18 tests** (6 from Phase 1 + 6 from Phase 2 + 6 from Phase 3) passed in **0.50 seconds**.

---

### Accidents, Errors & Difficulties Encountered (Phase 3)

1. **SQLite `OperationalError` During Our Pre-Implementation FTS5 Probe**
   - *What happened*: While running a quick terminal sanity check on Python 3.14's built-in `sqlite3` (3.53.1) before writing `store.py`, our inline test command failed with `sqlite3.OperationalError: near "A": syntax error`.
   - *Why*: In that quick one-liner shell test, we accidentally pasted escaped double quotes (`"\"A\" OR \"Search\""`) directly inside a double-quoted SQL string instead of passing the search expression through a bound SQL parameter (`MATCH ?`). SQLite saw unescaped `"A"` inside the SQL string itself.
   - *How we fixed it*: Switched the probe—and strictly designed `SQLiteRAGStore.search_bm25`—to always bind the sanitized FTS5 string via a parameterized `?` placeholder (`WHERE chunks_fts MATCH ?`). That eliminated the syntax error immediately and guarantees user queries can never inject broken SQL.

2. **Test Failure on `O(n^2)` in `test_sanitize_fts_query_handles_ai_notation_and_fts_operators`**
   - *What happened*: Our very first full test run failed 1 of 18 tests (`AssertionError` on `O(n^2)`), because the test initially expected `sanitize_fts_query("O(n^2)")` to return `"O"`, whereas the function returned `""`.
   - *Why*: Tokenizing `"O(n^2)"` produces three single-character pieces (`O`, `n`, `2`), and our noise filter intentionally drops single characters except `"a"` (for `A*`) and `"q"` (for `Q-learning`) so common stray digits/letters don't flood BM25 results.
   - *How we fixed it*: Confirmed that dropping standalone single-char noise is the right behavior—dense vector search handles pure notation while `"time complexity O(n^2)"` keeps `"time"` and `"complexity"`. We updated the test to explicitly verify both standalone `"O(n^2)"` (safely yields `""` without crashing) and `"time complexity O(n^2)"` (yields `'"time" OR "complexity"'`), after which all 18 tests passed.

3. **Guarding Against Cross-Process Cache Staleness & Fake `0.0` Dense Scores**
   - *What happened (design pitfalls caught and solved during Phase 3)*:
     - First, if `rag serve` stays running in one terminal while you run `rag ingest` in another, a simple in-memory cache counter wouldn't notice that a separate process updated `data/rag.db`. Combining SQLite's `PRAGMA data_version` with our local write counter automatically detects external commits and refreshes the RAM matrix.
     - Second, if a chunk is retrieved purely via BM25 keyword match (falling just outside the top-20 dense cutoff), leaving its `dense_score` as `0.0` would wrongly trigger Phase 4's low-relevance fallback gate. Adding `score_chunks_dense` backfills the chunk's exact cosine similarity from RAM so the grounding gate stays truthful.

---

### Phase 3 Status
- **Status**: Complete and verified (18/18 total tests passing across Phases 1, 2, and 3).

---

## Chapter 4: Phase 4 — Multi-Turn Query Rewriting & Citation-Grounded Generation

### Starting Point & Goal

Phase 3 gave us a hybrid search engine that finds the top lecture-note passages for any search query. Phase 4 turns those retrieved passages—plus any earlier conversation history—into accurate, readable answers using **Anthropic Claude**, while obeying two strict guarantees:
1. **Follow-up questions work naturally**: If a student asks *"What is A\* search?"* and then follows up with *"Give me an example of that"*, our system resolves *"that"* before searching the notes.
2. **Trustworthy, exact citations (and honest fallback)**: Every claim grounded in the lecture PDFs carries a character-verified quote (`cited_text`) and clickable `[1]`, `[2]` badge pointing to the exact file and page number. If a topic is **not** covered in the notes, the student sees an explicit warning before any general AI explanation.

---

### Step-by-Step Guide (How to Recreate Phase 4)

#### 1. Creating the Generation Package (`src/rag/generation/__init__.py`)
We created `src/rag/generation/` and re-exported its prompts, sentinel tokens, `QueryRewriter`, `CitationAnswerer`, and `format_page_label` helper so Phase 5's service layer can wire them in cleanly.

#### 2. Writing Clear Prompt Rules & Grounding Sentinels (`src/rag/generation/prompts.py`)
We defined three specialized system prompts:
- **Follow-up rewriter prompt (`REWRITE_SYSTEM_PROMPT`)**: Instructs Claude Haiku to use prior conversation turns *only* to resolve pronouns or missing context (turning *"give me an example of that"* into `"concrete example of A* search"`), keep exact AI terms (`A*`, `BFS`, `DFS`, `alpha-beta`, `CSP`, `MDP`, `Q-learning`), output a single plain line with no surrounding quotes, and never answer the question itself.
- **Grounded teaching assistant prompt (`GROUNDED_SYSTEM_PROMPT`)**: Sets Claude Sonnet's persona as a clear, concise university AI module teaching assistant. It instructs Claude to rely primarily on the attached lecture-note documents so Anthropic's native Citations API attaches verified quotes. If the attached notes don't answer the question—or only answer part of it—Claude begins line 1 with an internal marker (`[[FALLBACK]]` or `[[PARTIAL]]`) followed by an explicit student notice before giving supplemental AI context.
- **Low-relevance fallback prompt (`FALLBACK_SYSTEM_PROMPT`)**: Used when no PDF chunks pass our minimum similarity threshold (or when no PDFs have been indexed yet), reminding Claude to warn the student upfront (*"This topic wasn't found in your uploaded lecture notes. Here is a general AI explanation:"*) before giving a concise undergraduate-level overview.

Why sentinel tokens instead of forcing JSON output? Anthropic's native Citations API cannot be combined with strict JSON structured output mode. Using tiny leading sentinel tags (`[[FALLBACK]]`, `[[PARTIAL]]`)—which Python strips immediately before displaying—gives us reliable UI grounding badges while keeping native Citations enabled.

#### 3. Building the Multi-Turn Query Rewriter (`src/rag/generation/rewriter.py`)
We built `QueryRewriter.rewrite(question, history)`:
- **Zero overhead on Turn 1**: When there is no prior conversation history (or only empty turns), it immediately returns the original question with `rewritten_query = None`—making zero extra API calls and adding zero delay.
- **Fast Haiku rewrite on Turn 2+**: When history exists, it sends the recent turns (truncated to 400 characters per turn to keep token cost tiny) plus the latest question to **Claude Haiku (`claude-haiku-5-5`)** at temperature `0.0`.
- **Clean output normalization**: Takes the first non-empty line and strips any accidental wrapping quotation marks (`"` or `'`). If Haiku ever returns nothing useful, it safely falls back to the original question.

#### 4. Building the Citation-Grounded Answerer (`src/rag/generation/answerer.py`)
We built `CitationAnswerer.generate(question, history, candidates)` around Anthropic's native **Citations API**:
- **Relevance threshold gate**: Checks the highest semantic cosine score (`dense_score`) among the retrieved chunks. If no chunks were found—or the best score falls below `MIN_RELEVANCE_SCORE` (`0.40`)—it skips attaching unrelated documents altogether and calls `_generate_fallback`, returning `"general_fallback"` with zero citations.
- **Packaging chunks as native `document` blocks**: When notes are relevant, each chunk is wrapped into an Anthropic plain-text `document` block titled with its filename and formatted page span (`p. 4` or `pp. 4-5` via `format_page_label`), carrying its course title and section heading in `context`, and setting `citations: {"enabled": True}` uniformly on every block. Why native `document` blocks? Claude returns character-verified exact `cited_text` spans tied to each document index (preventing hallucinated quotes) and Anthropic does not bill quoted `cited_text` toward output token costs.
- **Assembling & deduplicating `[1]`, `[2]` citations (`_assemble_citations`)**: Walks every text block in Claude's response, checks its attached citation locations, ignores any invalid or out-of-range `document_index`, and deduplicates identical `(document_index, cited_text)` quotes so citing the same passage twice reuses `[1]` instead of creating duplicate source cards. It inserts clean `[N]` markers after each cited block without adding double spaces when text already ends in whitespace.
- **Deterministic grounding classification**: Strips `[[FALLBACK]]` or `[[PARTIAL]]` tags and assigns `grounding` safely:
  - `[[FALLBACK]]` with no citations → `"general_fallback"`
  - `[[PARTIAL]]` (or `[[FALLBACK]]` alongside citations) → `"partial"`
  - Verified citations with no fallback tag → `"notes"`
  - Zero citations attached despite passing documents → defaults safely to `"general_fallback"` so uncited text is never mislabeled as official lecture notes.

#### 5. Writing and Running Offline Generation Tests (`tests/test_generation.py`)
We wrote 6 offline unit tests using real `anthropic.types.TextBlock` and `anthropic.types.CitationCharLocation` SDK objects inside a stubbed Anthropic client (spending \$0 in API credits):
- Confirming Turn 1 skips Claude Haiku completely (`0` API calls).
- Confirming Turn 2 calls Haiku with conversation context, strips wrapping quotes/extra lines, and falls back safely on blank outputs.
- Confirming native `document` blocks, inline `[1]` / `[2]` placement, duplicate-quote deduplication, out-of-range citation guards, and exact `CitationItem` fields.
- Confirming empty candidates and sub-threshold `dense_score` trigger fallback mode with zero document blocks attached.
- Confirming `[[FALLBACK]]`, `[[PARTIAL]]`, and uncited-reply safety classification.
- Confirming single-page (`p. 4`) and multi-page (`pp. 4-5`) formatting.

All **24 tests** across Phases 1–4 passed in **2.34 seconds**.

---

### Accidents, Errors & Difficulties Encountered (Phase 4)

1. **Verifying `anthropic==2.12.0` SDK Citation Field Names Before Coding**
   - *What happened*: Rather than guessing the exact attribute names on Anthropic's Python SDK citation models (`TextBlock` and `CitationCharLocation`), we inspected `anthropic==2.12.0` first in Python. That confirmed `TextBlock` exposes `citations`, `text`, and `type`, and `CitationCharLocation` exposes `cited_text` and `document_index` (alongside `document_title`, `start_char_index`, `end_char_index`, `file_id`, and `type`).
   - *Why it helped*: Matching exact SDK types from day one meant all 6 generation tests—built with real SDK `TextBlock` and `CitationCharLocation` instances—passed on the first run with zero schema mismatches.

2. **Edge Cases Handled Proactively in Rewriting & Citation Assembly**
   - *Accidental quotes from Haiku*: Small rewrite models occasionally wrap a rewritten query in double quotes or add a second line; `QueryRewriter` strips extra lines and outer quotes cleanly.
   - *Spacing before `[1]` badges & repeated quotes*: Inserting `" [1]"` blindly after text ending in a newline or space creates awkward double spacing, and citing the same quote across paragraphs creates noisy duplicate cards. `_assemble_citations` checks trailing whitespace and keys deduplication on `(document_index, cited_text)`.
   - *Uncited grounded fallback*: Even if retrieved chunks pass the `0.40` similarity cutoff, Claude might answer from general knowledge without attaching any citation object. Defaulting zero-citation answers to `"general_fallback"` guarantees students never see an unverified answer wearing a green `"Cited from Lecture Notes"` badge.

---

### Phase 4 Status
- **Status**: Complete and verified (24/24 total tests passing across Phases 1–4).

---

## Chapter 5: Phase 5 — Service Orchestrator, CLI, FastAPI Backend & Built-In Chat UI

### Starting Point & Goal

Phases 1 through 4 gave us every piece of the engine—settings, PDF parsing/chunking, local embeddings + hybrid SQLite search, query rewriting, and citation-grounded Claude generation. Phase 5 ties all of those pieces together behind one shared coordinator and gives us two clean ways to use the chatbot:
1. A **`uv run rag` terminal CLI** for managing PDFs, checking system health, asking quick questions, and starting the server.
2. A **FastAPI web API + lightweight single-page chat UI** ready for students to use right away—and designed so a chat widget on your future university course website can plug straight into the same backend endpoints.

---

### Step-by-Step Guide (How to Recreate Phase 5)

#### 1. Building the Shared Application Service (`src/rag/service.py`)
Rather than putting business logic inside CLI commands or web routes—which would force us to duplicate code—we built `RAGService` as the single coordinator:
- **Lazy Claude setup**: When `RAGService.from_settings(settings)` is created, it opens the SQLite database (`SQLiteRAGStore`) and sets up the lazy local embedder (`FastEmbedder`), without demanding an Anthropic API key right away. Only when someone actually asks a question does `_ensure_generators()` validate `ANTHROPIC_API_KEY` and spin up `QueryRewriter` and `CitationAnswerer`. That keeps `rag ingest` and `rag status` working completely offline.
- **Full question-answering pipeline (`answer`)**:
  1. Validates that the question is not empty/whitespace (`ValueError` if blank) and reuses the client's `session_id` (or creates a new UUID).
  2. Loads the recent conversation turns from SQLite (`max_history_turns`, default 6).
  3. Passes follow-up questions through `QueryRewriter` (skipped on Turn 1).
  4. Runs hybrid semantic + BM25 search via `HybridRetriever`.
  5. Generates a citation-verified answer (or explicit general-AI fallback) via `CitationAnswerer`.
  6. Saves the user question and assistant reply into SQLite **only after** generation succeeds, so failed API calls never pollute chat history.
  7. Returns a complete `AnswerResponse` object.

#### 2. Building the Terminal CLI (`src/rag/cli.py` & `src/rag/__init__.py`)
We replaced the initial `"Hello from rag!"` placeholder in `src/rag/__init__.py` with a proper `argparse` + `rich` CLI wired to `uv run rag`:
- **`uv run rag ingest [--dir PATH] [--force]`**: Syncs PDFs incrementally and prints a neat summary table showing `Added`, `Updated`, `Skipped (unchanged)`, `Removed`, `Total Chunks in DB`, and `Elapsed (s)`.
- **`uv run rag status`**: Prints a status panel (`PDF Folder`, `Database` path & KB size, `Chunks`, and whether `ANTHROPIC_API_KEY` is configured or missing) plus a table listing every indexed lecture PDF with its page and chunk counts.
- **`uv run rag ask "<question>" [--session UUID]`**: Runs a single question directly in the terminal, prints the rewritten query if it was a follow-up, renders the answer inside a panel showing the grounding mode, and prints every numbered `[1]`, `[2]` citation with filename, page range, heading, and exact quote. Handles missing API keys or empty questions cleanly with a friendly red message instead of a stack trace.
- **`uv run rag serve [--host 127.0.0.1] [--port 8000] [--reload]`**: Starts the FastAPI web server via Uvicorn.

#### 3. Building the FastAPI REST Backend (`src/rag/api/__init__.py` & `src/rag/api/app.py`)
We implemented a factory function `create_app(service=None, settings=None)` so production startup creates and closes `RAGService` cleanly via FastAPI's `lifespan` manager, while automated tests can inject an isolated offline service:
- **CORS ready for website embedding**: Configured FastAPI's `CORSMiddleware` from `CORS_ORIGINS` in `.env`, automatically setting `allow_credentials=False` whenever wildcard `"*"` is used (and `True` for explicit website domains) so browsers never reject cross-origin requests.
- **Five clean endpoints**:
  - `GET /`: Serves our built-in single-page chat interface (`index.html`).
  - `GET /api/health`: Reports `"status": "ok"`, indexed `documents` count, `chunks` count, and `api_key_configured`.
  - `GET /api/documents`: Returns the list of indexed lecture PDFs.
  - `POST /api/chat`: Accepts `{question, session_id?}` and returns the full `AnswerResponse` (mapping validation or missing-key `ValueError`s to a clean HTTP `400`).
  - `DELETE /api/sessions/{session_id}`: Clears stored multi-turn history for that session so the user can start fresh.

#### 4. Building the Zero-Build Single-Page Chat UI (`src/rag/api/static/index.html`)
Instead of introducing Node.js or React tooling right now, we built a responsive, single-file HTML/CSS/JavaScript chat UI with zero build steps:
- **Left sidebar**: Displays a `+ New Chat` button, live system status from `GET /api/health` (showing a friendly orange warning banner if `ANTHROPIC_API_KEY` isn't set yet), and a list of indexed PDFs from `GET /api/documents`.
- **Main chat panel**: Shows user and assistant message bubbles, a `"Searching lecture notes..."` loading placeholder while waiting, and persists `sessionId` in browser `localStorage` so page refreshes keep your conversation alive.
- **Trust badges & interactive citations**:
  - Every assistant reply shows a color-coded badge: green **Cited from Lecture Notes**, amber **Notes + General AI**, or slate **General AI Fallback — Not in Notes**.
  - Follow-up turns display a subtle *"Searched as: ..."* line showing how the query rewriter expanded the question.
  - All returned text is HTML-escaped first for XSS safety before rendering lightweight bold/code styling and turning `[1]`, `[2]` markers into clickable citation pills. Clicking any `[N]` pill expands, highlights, and scrolls smoothly to its source card below the answer, revealing the exact filename, page span, heading, verified `cited_text` quote, and surrounding chunk excerpt.
- **Future website widget ready**: The core `askRAG(question, currentSessionId, apiBase)` JavaScript function is cleanly isolated so you can drop it straight into your future university course website.

#### 5. Writing and Running Full End-to-End Tests (`tests/test_api.py`)
We added 4 end-to-end tests using FastAPI's `TestClient`, synthetic PDFs ingested through Phase 2 + Phase 3, and real Anthropic SDK citation objects inside stubbed responses:
- Verifying `GET /` serves the chat UI, `GET /api/health` reports accurate document/chunk/key status, and `GET /api/documents` lists indexed PDFs.
- Verifying a full 3-turn chat lifecycle: Turn 1 returns grounded citations with `rewritten_query = None`, Turn 2 reuses `session_id` and triggers follow-up query rewriting, `DELETE /api/sessions/{id}` clears memory, and Turn 3 behaves like a fresh Turn 1 again.
- Verifying low-relevance queries return `"general_fallback"` with empty citations, whitespace-only questions return HTTP `400`, and missing `ANTHROPIC_API_KEY` returns a clear HTTP `400`.
- Verifying all `rag` CLI subcommands (`ingest`, `status`, `ask`, `serve`) parse flags properly.

We ran the complete test suite (`uv run --offline pytest -v`) and verified `uv run --offline rag --help` and `uv run --offline rag status`. All **28 tests** across all 5 phases passed in **4.17 seconds**, and the CLI commands ran cleanly (even creating a starter 44 KB `data/rag.db` and reporting `MISSING (set in .env)` for the unset API key without crashing).

---

### Accidents, Errors & Difficulties Encountered (Phase 5)

1. **Browser CORS Rule with Wildcard `*` and Credentials**
   - *What happened (protocol pitfall prevented during API setup)*: Standard browser Fetch/CORS specifications forbid pairing `Access-Control-Allow-Origin: *` with `Access-Control-Allow-Credentials: true`. Enabling `allow_credentials=True` unconditionally while `CORS_ORIGINS=*` is the default would cause browsers to block cross-origin requests once you connect an external website frontend.
   - *How we solved it*: In `src/rag/api/app.py`, `allow_credentials` is enabled only when explicit origins are configured (`active_settings.cors_origins != ["*"]`).

2. **Safe Handling of Blank Questions & Missing API Keys in HTTP Requests**
   - *What happened (edge case handled in FastAPI + UI)*: A whitespace-only string passes Pydantic's `min_length=1` check, and a fresh setup without `ANTHROPIC_API_KEY` raises `ValueError` inside `RAGService`. Without explicit handling, FastAPI would return an ugly `500 Internal Server Error`.
   - *How we solved it*: `POST /api/chat` catches `ValueError` and returns a clean `400 Bad Request` with the exact explanation, and the sidebar checks `/api/health` on load to warn upfront if the API key hasn't been added to `.env` yet.

3. **Running `rag status` Created `data/rag.db` Early (Harmless & Gitignored)**
   - *What happened*: Testing `uv run --offline rag status` on an empty project automatically initialized an empty 44 KB `data/rag.db` schema file.
   - *Status*: Expected and safe—`data/rag.db` is already excluded by `.gitignore`, and running `rag ingest` later populates it seamlessly.

4. **Live Turn-2 Crash: `TypeError: Messages.create() got an unexpected keyword argument 'temperature'`**
   - *What happened*: During live browser testing on `http://127.0.0.1:8000`, `GET /`, `/api/health`, and `/api/documents` loaded cleanly (showing all 11 uploaded PDFs / 86 chunks), and Turn 1 succeeded or had already stored a chat turn in `data/rag.db`—then asking `"What's the formula for SSE"` with existing session history triggered an HTTP `500 Internal Server Error` inside `QueryRewriter.rewrite()`. The server traceback showed `Messages.create() got an unexpected keyword argument 'temperature'`.
   - *Why*: Two things combined to hide this until live testing:
     1. Version `2.12.0` of the `anthropic` Python SDK removed the `temperature` parameter from `Messages.create()`. Our Turn-2 query rewriter (`src/rag/generation/rewriter.py`) still passed `temperature=0.0`, whereas Turn 1 skipped `QueryRewriter` completely so Turn 1 never hit that call.
     2. Our offline test stubs (`_StubMessagesAPI.create` and `_StubMessages.create`) accepted arbitrary `**kwargs`, so tests passed without checking against the real `anthropic.resources.Messages.create` parameter list. Also, `POST /api/chat` did not catch `anthropic.APIError`, turning any SDK or upstream error into an opaque `Request failed (500)` in the chat UI.
   - *How we fixed it*:
     1. Removed `temperature=0.0` from `QueryRewriter.rewrite` in `src/rag/generation/rewriter.py` (leaving only valid v2 parameters: `model`, `max_tokens`, `system`, `messages`).
     2. Hardened both offline test stubs (`tests/test_generation.py` and `tests/test_api.py`) using Python's `inspect.signature(anthropic.resources.Messages.create).bind(...)` so any invalid or removed SDK parameter immediately fails automated tests.
     3. Added explicit `anthropic.APIStatusError` and `anthropic.APIError` handlers in `src/rag/api/app.py` (and `src/rag/cli.py`), plus a new `test_chat_surfaces_anthropic_api_errors_cleanly` test, so any upstream API issue (bad key, retired model ID, network error) displays a clear readable message in the chat UI instead of `Request failed (500)`.

---

### How to Run the Finished App Live (Quick Start)

1. **Add your Anthropic API key**: Open `.env` (or copy `.env.example` to `.env`) and set `ANTHROPIC_API_KEY` to your real Anthropic key.
2. **Add your lecture PDFs**: Drop your digital AI module PDF notes and slides into `data/pdfs/`.
3. **Index your notes**: Run `uv run rag ingest` in the project folder. *(On the very first run, FastEmbed will download the ~67 MB local `BAAI/bge-small-en-v1.5` embedding model once. Running `uv run rag ingest` again later skips unchanged files automatically.)*
4. **Check status (optional)**: Run `uv run rag status` to verify every PDF, page count, chunk count, and API key status.
5. **Launch the chatbot**: Run `uv run rag serve` and open `http://127.0.0.1:8000` in your browser—or ask single questions straight in the terminal with `uv run rag ask "Your question here"`.

---

### Project Status
- **All 5 Phases Complete**: Phases 1–5 implemented, verified end-to-end (**29/29 tests passing** after live bugfix), and documented in full.

---

## Chapter 6: UI Polish — Markdown Viewer, LaTeX Formula Rendering & Academic UX

### Starting Point & Goal

Once the live chatbot answered questions with real citations, we noticed two things right away when looking at the browser interface:
1. AI module explanations are full of mathematical formulas (like Sum of Squared Errors, backpropagation gradients, Bellman equations, and probabilities), Markdown headings, bullet lists, tables, and pseudocode—which our initial plain-text formatter didn't render properly.
2. In the left sidebar, the 11 lecture PDFs sorted alphabetically as text (`1._...`, `10._...`, `11._...`, `2._...`) instead of numeric lecture order (`1, 2, ..., 10, 11`).

The goal of this polish pass was to upgrade the zero-build web UI (`src/rag/api/static/index.html`) into a clean academic **Markdown + LaTeX math viewer** and tune Claude's system prompts (`src/rag/generation/prompts.py`) to emit consistent Markdown and LaTeX—while preserving clickable `[1]`, `[2]` citations and strict XSS safety.

---

### Step-by-Step Guide (How We Polished the UI)

#### 1. Instructing Claude to Use Clean Markdown & LaTeX (`src/rag/generation/prompts.py`)
We added one clear formatting rule to both `GROUNDED_SYSTEM_PROMPT` and `FALLBACK_SYSTEM_PROMPT` instructing Claude to structure explanations in clean Markdown (headings, lists, tables, code blocks) and write all equations using standard LaTeX (`$...$` for inline math and `$$...$$` on its own line for display equations), without altering any grounding or sentinel rules.

#### 2. Adding Zero-Build Markdown, Sanitization & KaTeX Libraries (`src/rag/api/static/index.html`)
Still keeping our zero-build single-file design (no Node/Vite/React required), we loaded three lightweight browser libraries from jsDelivr CDN:
- **Marked**: Parses GitHub-Flavored Markdown (headings, lists, tables, blockquotes, and fenced code blocks).
- **DOMPurify**: Sanitizes all generated HTML before inserting it into the page so untrusted PDF content or user input can never inject scripts.
- **KaTeX**: Typesets inline and display LaTeX math formulas cleanly. If a user ever opens the page offline without CDN access, our JavaScript gracefully falls back to clean HTML-escaped text and `<code>` blocks instead of throwing errors.

#### 3. Building a Safe "Code → Math → Markdown → KaTeX → Citations" Pipeline
Naively running a Markdown parser followed by KaTeX breaks mathematical formulas (for example, Markdown turns `_` inside `y_i - \hat{y}_i` into `<em>` italics and eats `\\` line breaks inside matrices). Likewise, replacing `[1]` with a regex across raw HTML can accidentally corrupt array indexing like `arr[1]` inside a code block or subscript inside a KaTeX formula.

We solved both in `renderMarkdownWithMath(rawText, citations)` using a 6-stage pipeline:
1. **Stash code blocks & inline code first**: Temporarily replace fenced code blocks and backtick code spans with placeholders so `$` symbols inside code (such as shell variables) are never mistaken for LaTeX math.
2. **Stash LaTeX math before Markdown runs**: Extract display equations (`$$...$$`, `\[...\]`) and inline equations (`\(...\)`, `$...$` with non-space inner edges so prices like `$50` aren't treated as math) into placeholders.
3. **Restore code & parse + sanitize Markdown**: Put the stashed code blocks back, render GFM Markdown via `marked.parse(...)`, and sanitize the HTML with `DOMPurify`.
4. **Render KaTeX**: Swap every math placeholder with `katex.renderToString(...)` (display equations get centered, subtly shaded, horizontally scrollable boxes so long formulas never overflow on narrow screens).
5. **Attach `[N]` citation pills via DOM `TreeWalker`**: Walk only plain text nodes inside the rendered message—explicitly skipping `<pre>`, `<code>`, `<a>`, `<button>`, and `.katex` / `.katex-display` subtrees—and turn valid `[N]` markers into clickable citation pills.
6. **Enhance tables & code blocks**: Wrap Markdown tables in scrollable containers with clean borders and zebra striping, and add a top-right **Copy** button to every fenced code block.

#### 4. Polishing Academic UX & Fixing Sidebar Lecture Ordering
- **Natural numeric sorting**: Sorted `/api/documents` in the sidebar using `localeCompare(..., { numeric: true })` so lectures appear in true numerical order (`1._...`, `2._...`, ..., `10._...`, `11._...`).
- **Copy Markdown button**: Added a subtle **Copy Markdown** button in the top-right header bar of every assistant response (across from the grounding badge) so students or lecturers can copy formatted notes and equations straight into Notion or Obsidian.
- **Starter prompt chips & multi-line composer**: Added clickable starter prompt chips on the welcome card, replaced the single-line `<input>` with an auto-resizing `<textarea>` (`Enter` sends, `Shift+Enter` adds a newline), and added an animated `"Searching lecture notes..."` pulse indicator.

#### 5. Verifying Prompt & UI Changes (`tests/test_api.py`)
Added `test_ui_includes_markdown_katex_and_prompt_math_instructions` verifying that `GET /` serves the KaTeX/Marked/DOMPurify pipeline, natural numeric sorting, and the portable `askRAG` client, and that both system prompts instruct standard LaTeX math formatting.

---

### Accidents, Errors & Difficulties Encountered (Chapter 6)

1. **Failed Prompt Edit Due to Escaped Quotes**
   - *What happened*: Our first `edit_file` call on `src/rag/generation/prompts.py` failed to match because we escaped the Python triple quotes in the search target.
   - *How we fixed it*: Re-ran the edit with literal `"""` triple quotes matching the file cleanly.

2. **Preventing Markdown / Citation Collisions with Formulas & Code**
   - *What happened (design traps solved proactively)*:
     - Passing raw LaTeX straight into `marked` corrupts subscripts (`x_1`, `y_i`) into italic tags and breaks multi-line matrices (`\\`). Stashing LaTeX *before* Markdown parsing eliminates this completely.
     - Running a naive `[N]` string replacement over HTML corrupts `arr[1]` inside code blocks and brackets inside math formulas. Walking only safe text nodes via `document.createTreeWalker` keeps code and KaTeX math untouched.

---

### Current Project Status
- **Status**: Complete and verified (**30/30 tests passing** across Phases 1–5 + UI polish).
- **Live Server**: Restart `uv run rag serve` and reload `http://127.0.0.1:8000` (hard-refresh with `Ctrl+Shift+R` if your browser cached the earlier HTML).
