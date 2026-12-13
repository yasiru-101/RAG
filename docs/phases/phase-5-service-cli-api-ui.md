# Phase 5 — Service Orchestrator, CLI, FastAPI Backend & Built-In Chat UI

## Phase Goal & Prerequisites

Connect ingestion, hybrid retrieval, multi-turn memory, and citation-grounded generation inside one `RAGService` orchestrator, then expose it through:
1. A developer-friendly **`uv run rag`** CLI (`ingest`, `status`, `ask`, `serve`),
2. A **FastAPI** REST API with CORS configured for your future university course website, and
3. A lightweight, zero-build **single-page chat UI** with grounding trust badges and clickable `[1]` citation cards.

- **Prerequisite**: Phases 1–4 complete.
- **Outcome**: A fully working web and CLI Q&A chatbot today (`uv run rag serve`), plus a clean `/api/chat` contract ready to embed as a widget in your future website.

---

## Step 5.1: Shared Application Service (`src/rag/service.py`)

### What
Implement `RAGService` as the single orchestration layer coordinating SQLite chat history, follow-up query rewriting, hybrid retrieval, citation-grounded generation, and session persistence.

### Why
- **No Duplicated Business Logic**: Both `uv run rag ask` in the terminal and `POST /api/chat` in FastAPI delegate directly to `RAGService.answer()`, guaranteeing identical retrieval, rewriting, and citation behavior.
- **Clean Dependency Injection & Lazy API Client**: Accepting `store`, `embedder`, `rewriter`, and `answerer` in `__init__` makes offline FastAPI tests simple with a fake embedder and mocked Claude client, while lazy Anthropic initialization lets `ingest` and `status` run without an `ANTHROPIC_API_KEY`.

### How to Implement
1. **Construction (`__init__` and `from_settings`)**: Wire `Settings`, `SQLiteRAGStore`, `Embedder` (defaulting to `FastEmbedder` in `from_settings`), and `HybridRetriever`. Keep `_rewriter` and `_answerer` optional until `_ensure_generators()` is called.
2. **Lazy Claude initialization (`_ensure_generators`)**: Validate `settings.require_api_key()`, instantiate `anthropic.Anthropic(api_key=...)`, and create `QueryRewriter` + `CitationAnswerer`.
3. **Helper methods**:
   - `ingest(force=False)` → delegates to `ingest_directory(...)`.
   - `list_documents()` → delegates to `store.list_documents()`.
   - `clear_session(session_id)` → delegates to `store.clear_session(session_id)`.
4. **End-to-end Q&A (`answer(question, session_id=None)`)**:
   - Strip and validate non-empty `question` (raise `ValueError` if blank).
   - Generate a UUID string for `session_id` if none was supplied.
   - Load bounded history (`store.get_history(active_session, max_turns=settings.max_history_turns)`).
   - Rewrite follow-up questions (`rewriter.rewrite(clean_question, history)` — bypassed on Turn 1).
   - Retrieve top-`K` hybrid candidates (`retriever.retrieve(search_query, top_k=settings.top_k)`).
   - Generate grounded answer or explicit fallback (`answerer.generate(...)`).
   - Persist `(clean_question, answer_text)` via `store.append_turn(...)` only after generation succeeds, then return `AnswerResponse`.

---

## Step 5.2: CLI Entrypoints (`src/rag/cli.py` & `src/rag/__init__.py`)

### What
Build an `argparse` CLI under `uv run rag` with four subcommands (`ingest`, `status`, `ask`, `serve`) formatted with `rich`, and export `main` from `src/rag/__init__.py`.

### Why
- **Fast Weekly Course Updates**: Dropping new lecture PDFs into `data/pdfs/` and running `uv run rag ingest` prints a clear summary table (`Added`, `Updated`, `Skipped`, `Removed`, `Total Chunks`, `Elapsed`).
- **Terminal Inspection**: `rag status` and `rag ask` let you inspect indexed PDFs, database size, API key readiness, and exact citations without launching a browser.

### How to Implement

| Command | Flags / Args | Behavior |
| :--- | :--- | :--- |
| `uv run rag ingest` | `--dir` (override `PDF_DIR`), `--force` (ignore SHA-256 skip) | Runs `service.ingest()`, closes SQLite cleanly in `finally`, and prints a `rich` summary table |
| `uv run rag status` | *(none)* | Prints a `rich` status panel (`PDF Folder`, `Database` path & KB size, `Total Chunks`, `API Key` status) plus an `Indexed Lecture PDFs` table |
| `uv run rag ask "<q>"` | `question`, optional `--session` UUID | Calls `service.answer()`, renders the answer panel with grounding mode, and lists each `[N]` citation (`filename`, page span, heading, quoted text) |
| `uv run rag serve` | `--host` (`127.0.0.1`), `--port` (`8000`), `--reload` | Launches `uvicorn.run("rag.api.app:create_app", factory=True, ...)` |

Wire `src/rag/__init__.py` to import and export `main` from `rag.cli` so `[project.scripts] rag = "rag:main"` works out of the box.

---

## Step 5.3: FastAPI Backend (`src/rag/api/app.py`)

### What
Implement a FastAPI application factory `create_app(service=None, settings=None)` with lifespan resource management, CORS middleware, and five HTTP endpoints.

### Why
- **Future Website Widget Ready**: Exposing clean JSON REST endpoints with `CORSMiddleware` configured via `CORS_ORIGINS` lets your future university website embed a chat widget pointing at `POST /api/chat` with zero backend rewrite.
- **Testability via Factory**: Allowing tests to inject a pre-configured `RAGService` into `create_app(service=...)` makes `TestClient` tests fast and isolated, while production startup uses `RAGService.from_settings(active_settings)` inside FastAPI's `lifespan` context manager and closes SQLite cleanly on shutdown.

### How to Implement

1. **Request model (`ChatRequest`)**: Validate `question` (`min_length=1`, `max_length=2000`) and optional `session_id: str | None = None`.
2. **CORS Middleware**: Register `CORSMiddleware` using `active_settings.cors_origins`, allowing standard methods and headers.
3. **Endpoints**:

| Method & Path | Response | Behavior |
| :--- | :--- | :--- |
| `GET /` | `HTMLResponse` | Reads and serves `src/rag/api/static/index.html` (returns `404` if missing) |
| `GET /api/health` | JSON status dict | Returns `status: "ok"`, indexed `documents` count, `chunks` count, and boolean `api_key_configured` |
| `GET /api/documents` | `list[DocumentInfo]` | Lists all indexed PDFs (`filename`, `title`, `page_count`, `chunk_count`, `ingested_at`) |
| `POST /api/chat` | `AnswerResponse` | Calls `svc.answer(payload.question, session_id=payload.session_id)`; maps `ValueError` to HTTP `400` |
| `DELETE /api/sessions/{session_id}` | JSON status dict | Calls `svc.clear_session(session_id)` and returns `{"status": "cleared", "session_id": ...}` |

---

## Step 5.4: Lightweight Single-Page Chat UI (`src/rag/api/static/index.html`)

### What
Create a zero-build, responsive single-page HTML/CSS/JS chat interface served at `GET /`, featuring an indexed-PDF sidebar, New Chat button, grounding trust badges, clickable `[N]` citation pills, expandable source quote cards, and a reusable `askRAG()` JS client function.

### Why
- **Zero Frontend Build Step**: Pure HTML/CSS/JS avoids Node/Vite/React setup overhead right now while delivering a clean academic Q&A interface immediately.
- **Portable Widget Pattern**: Isolating `askRAG(question, sessionId)` in client JS lets you lift the exact same fetch contract into a floating widget on your future course website.
- **XSS Safety**: Escaping all returned answer text, headings, filenames, and quotes via `escapeHtml()` before rendering prevents malformed PDF text or user queries from injecting HTML.

### How to Implement
1. **Two-pane layout**:
   - **Left sidebar (`280px`)**: Title, `+ New Chat` button, and `#docList` populated on load from `GET /api/documents` (showing filename, page count, and chunk count, or a helpful `uv run rag ingest` prompt if empty).
   - **Main chat panel**: Scrollable `#messages` stream and bottom `#chatForm` input bar (`Ask` submit button).
2. **Session persistence**: Store `sessionId` in `localStorage` (`rag_session_id`) so page refreshes preserve multi-turn memory; clicking `+ New Chat` calls `DELETE /api/sessions/{id}`, clears `localStorage`, and resets `#messages`.
3. **Rendering assistant responses (`renderAssistantMessage`)**:
   - Display a color-coded **grounding badge** (`"Cited from Lecture Notes"` for `notes`, `"Notes + General AI"` for `partial`, `"General AI Fallback — Not in Notes"` for `general_fallback`).
   - If `rewritten_query` is present on a follow-up turn, render a subtle `"Searched as: ..."` note for transparency.
   - Escape the answer text, replace `[N]` markers with interactive `<span class="cit-pill">` elements, and render expandable `<details class="source-card">` elements for each entry in `citations` showing `[index] filename (page) — heading` and the exact `cited_text` quote.
   - Attach click listeners on each `[N]` pill to open, highlight, and smoothly scroll to its corresponding source card.

---

## Phase 5 Verification Checklist

### 1. Automated API & End-to-End Tests (`uv run pytest -v`)
Create `tests/test_api.py` using FastAPI `TestClient` with a temporary SQLite store, synthetic lecture PDFs, fake embedder, and mocked Claude client, verifying:
1. `GET /` returns `200 OK` HTML containing the chat UI.
2. `GET /api/health` and `GET /api/documents` report accurate indexed counts.
3. `POST /api/chat` returns a grounded answer with citations on Turn 1, preserves `session_id` and triggers query rewriting on Turn 2, and resets cleanly via `DELETE /api/sessions/{session_id}`.

### 2. Live Manual Verification (With Real PDFs & API Key)
1. Copy `.env.example` to `.env`, add your real `ANTHROPIC_API_KEY`, and drop 2–3 AI lecture PDFs into `data/pdfs/`.
2. Run `uv run rag ingest` twice in a row—confirm the first run adds the PDFs and the second run skips all unchanged files.
3. Run `uv run rag status` to verify document counts, chunk totals, and API key status.
4. Run `uv run rag serve`, open `http://127.0.0.1:8000`, and test:
   - **Direct lecture question** → green *"Cited from Lecture Notes"* badge, clickable `[1]` citation pills, and exact PDF page + quote matching your notes.
   - **Follow-up question** (e.g., *"Can you give me a concrete example of that?"*) → displays `"Searched as: ..."` and answers in context.
   - **Out-of-notes question** → explicit *"General AI Fallback — Not in Notes"* badge and clear notice before the general explanation.
