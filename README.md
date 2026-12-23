# Chatbot for AI Module (Local RAG Assistant)

A fast, on-device **Retrieval-Augmented Generation (RAG)** Q&A chatbot built for studying and teaching a university Artificial Intelligence module. Drop your digital lecture PDFs into `data/pdfs/`, ask questions in a clean web UI, and get Markdown + LaTeX math answers backed by exact, clickable PDF page citations.

---

## What This Is

- **Notes-First Q&A with Verified Citations**: Retrieves the most relevant passages from your lecture PDFs and sends them to Anthropic's Claude via the native **Citations API**, attaching clickable `[1]`, `[2]` badges linked to exact filenames, page spans, headings, and quoted source text.
- **Honest Fallback**: When a topic isn't covered in your uploaded notes, the chatbot clearly labels the reply as a **General AI Fallback — Not in Notes** so you never confuse outside knowledge with course material.
- **Hybrid Search (Semantic + Keyword)**: Combines local dense vector similarity with SQLite FTS5 BM25 keyword search (via Reciprocal Rank Fusion) so conceptual questions *and* exact AI notation (`A*`, `Q-learning`, `alpha-beta`, `CSP`, `MDP`) both retrieve accurately.
- **Multi-Turn Memory & Saved Chats**: Rewrites follow-up questions (like *"Give me an example of that"*) into standalone search queries using Claude Haiku and saves past chats locally in SQLite so you can switch between them in the **Recent Chats** sidebar.
- **Local-First & Offline-Ready UI**: PDF parsing, local embeddings, hybrid search, SQLite storage, and the web UI (including bundled Marked, DOMPurify, and KaTeX math fonts) all run on your device—only the Claude answer calls require an internet connection and your `ANTHROPIC_API_KEY`.
- **Clean Academic Interface**: Supports **Dark & Light mode** (sun/moon toggle), **Markdown + LaTeX equations**, code block & Markdown copy buttons, and a live **Sync PDFs** button to index newly added files without restarting.

---

## Tools & Tech Stack Used

| Layer | Tool / Library | Why It's Used |
| :--- | :--- | :--- |
| **Runtime & Packaging** | **Python 3.14+** & **`uv`** | Fast reproducible dependency management and isolated virtual environment (`uv.lock`) |
| **LLM & Citations** | **Anthropic Claude** (`anthropic>=2.12.0`) | `claude-sonnet-5-5` for grounded answers with native character-verified Citations API; `claude-haiku-5-5` for fast multi-turn query rewriting |
| **PDF Parsing** | **PyMuPDF** (`pymupdf>=1.25.0`) | Extracts reading-order text, detects slide/section headings via font size, repairs line-wrap hyphens, and preserves 1-based page numbers |
| **Local Embeddings** | **FastEmbed** (`BAAI/bge-small-en-v1.5`) | Free local ONNX CPU embeddings (~67 MB downloaded once) — zero embedding API cost and only one API key needed |
| **Search & Storage** | **SQLite (`FTS5`)** + **NumPy** | Single portable `data/rag.db` storing documents, chunks, FTS5 BM25 keyword index, `float32` embedding vectors (sub-ms cosine search), and chat history |
| **Backend API** | **FastAPI** + **Uvicorn** | Decoupled REST API (`POST /api/chat`, `POST /api/ingest`, `GET /api/sessions`, etc.) serving the built-in UI and ready for any local frontend |
| **Config & Schemas** | **Pydantic v2** & **`pydantic-settings`** | Strict typed `.env` configuration and shared data contracts across all layers |
| **CLI Output** | **Rich** | Formatted terminal tables and citation panels for `uv run rag` commands |
| **Web UI (Zero-Build)** | **HTML/CSS/JS** + **Marked**, **DOMPurify**, **KaTeX** | Offline-bundled Markdown parser, XSS sanitizer, and LaTeX math renderer (with all 20 KaTeX `.woff2` fonts stored locally) |
| **Automated Tests** | **Pytest**, **`pytest-asyncio`**, **HTTPX** | Fast offline test suite using synthetic PyMuPDF lecture PDFs and SDK-validated Claude mocks |

---

## How to Install & Run on Your Device

### 1. Prerequisites
- **Python 3.14+**
- **`uv`** installed (`https://docs.astral.sh/uv/`)
- An **Anthropic API key** (`ANTHROPIC_API_KEY`) for answering questions *(not needed for indexing PDFs or running tests)*

### 2. Clone & Install Dependencies

```bash
# Clone the repository and move into the project folder
git clone https://github.com/yasiru-101/RAG
cd RAG

# Create .venv and install all pinned dependencies from uv.lock
uv sync
```

### 3. Configure Environment Variables

```bash
# Copy the template config file to a local .env (gitignored so your key stays private)
cp .env.example .env
```

Open `.env` and set your real API key (and optionally adjust models or retrieval limits):

```dotenv
# Paste your Anthropic API key here (required for asking questions)
ANTHROPIC_API_KEY=sk-ant-your-real-key-here

# Default models (change to claude-sonnet-4-6 / claude-haiku-4-5 if needed for your tier)
CLAUDE_MODEL=claude-sonnet-5-5
CLAUDE_REWRITE_MODEL=claude-haiku-5-5

# Local origins allowed to call the FastAPI backend
CORS_ORIGINS=http://127.0.0.1:8000,http://localhost:8000,http://localhost:3000
```

### 4. Add Your Lecture PDFs & Launch

1. Copy your digital PDF lecture notes or slides into `data/pdfs/`.
2. Start the chatbot with one command:

```bash
# Sync new/changed PDFs, launch the local server, and open http://127.0.0.1:8000
uv run rag serve --sync --open
```

> On your very first sync, **FastEmbed** downloads the local `BAAI/bge-small-en-v1.5` embedding model (~67 MB) once and caches it locally. Subsequent startups and syncs skip unchanged PDFs automatically via SHA-256 hashing.

*(If `uv` ever complains about a parent workspace folder outside this repo, invoke `.venv/bin/rag serve --sync --open` directly instead.)*

---

## Everyday Usage & CLI Commands

- **Add, replace, or delete PDFs while running**: Drop or remove `.pdf` files in `data/pdfs/` and click **Sync PDFs** in the left sidebar — changes take effect immediately with **no restart needed**.
- **Restart when needed**: You only need to stop (`Ctrl + C`) and restart (`uv run rag serve --sync --open`) after closing the app or editing `.env` settings.

```bash
# Incrementally index new, modified, or deleted PDFs from data/pdfs/
uv run rag ingest

# Force re-indexing of every PDF regardless of file hash
uv run rag ingest --force

# Check indexed PDFs, chunk totals, database size, and API key readiness
uv run rag status

# Start the web server without auto-syncing or opening a browser tab
uv run rag serve
```

---

## Project Layout

```text
# High-level repository structure
RAG/
├── .env.example              # Documented environment variable template
├── pyproject.toml            # Python 3.14 dependencies & `rag` CLI script
├── data/
│   ├── pdfs/                 # Drop your digital lecture PDFs here
│   └── rag.db                # Auto-generated SQLite index + saved chats (gitignored)
├── src/rag/
│   ├── config.py             # Typed settings loaded from .env
│   ├── models.py             # Shared Pydantic domain models
│   ├── service.py            # Core RAGService orchestrator
│   ├── cli.py                # `uv run rag` commands (ingest, status, ask, serve)
│   ├── ingestion/            # PyMuPDF parser, chunker, SHA-256 incremental pipeline
│   ├── retrieval/            # FastEmbed wrapper, SQLite FTS5/vector store, RRF hybrid search
│   ├── generation/           # Prompts, Haiku query rewriter, Sonnet native Citations API
│   └── api/
│       ├── app.py            # FastAPI endpoints & static asset mounting
│       └── static/
│           ├── index.html    # Dark/light Markdown + LaTeX math chat UI
│           └── vendor/       # Offline-bundled Marked, DOMPurify, KaTeX & fonts
└── tests/                    # Offline pytest suite covering every layer
```
