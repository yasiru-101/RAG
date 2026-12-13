# Project Rules & Engineering Guidelines

> [!NOTE]
> This file defines the active project rules for the **University AI Module RAG** repository.
> Antigravity automatically discovers and loads `AGENTS.md` at the repository root on every turn.
> You can edit or append new rules here at any time.

---

## Coding & Documentation Rules

### 1. Comment Every Code Block
- **Mandatory Coverage**: Every code block written in this repository—across application source code (`src/`), automated tests (`tests/`), helper scripts, configuration snippets, and Markdown documentation (`docs/`)—must contain clear comments explaining its purpose and non-obvious logic.
- **What to Comment**:
  - Every module, class, and function/method must have a concise docstring explaining its responsibility, inputs, and outputs.
  - Every non-trivial logical block inside functions (e.g., parsing heuristics, chunk boundary rules, FTS5 sanitization, RRF scoring, citation index mapping) must have inline `#` comments explaining **why** the step exists and any invariants or edge cases it guards.
  - SQL DDL/queries, shell commands, TOML/dotenv configs, and HTML/CSS/JS blocks must include comments (`--`, `#`, `<!-- -->`, `//`, `/* */`) explaining each section or command.
- **Comment Quality**:
  - Focus on *intent*, *why*, and *edge-case guarantees* rather than restating obvious syntax (avoid noise like `# set x to 1`).

### 2. Maintain `VLOG.md` & `WEB_VLOG.md` (Plain-English Build Journals)
- **Separate Journals by Subproject**: `VLOG.md` documents the Python RAG backend (`src/rag/`, `tests/`), while `WEB_VLOG.md` documents the Next.js AI teaching website (`web/`) under the exact same plain-English, zero-code-block rules.
- **Update on Every Change**: Whenever a phase or feature is built, a configuration or file changes, a bug/error is fixed, or an unexpected difficulty is encountered, record it in the corresponding journal (`VLOG.md` or `WEB_VLOG.md`) at the repository root.
- **Plain English & Reproducible**: Write in clear, everyday English that anyone can understand—even without reading source code—so a reader can follow the steps and recreate the entire project from scratch.
- **No Code Blocks**: Do not include fenced code blocks or raw code listings in `VLOG.md`. Describe files, settings, tools, decisions, and logic in plain prose, bullet points, and tables.
- **Chapter-by-Chapter Structure**: Organize `VLOG.md` into chapters, with one chapter per build phase (Chapter 1 for Phase 1, Chapter 2 for Phase 2, and so on).
- **Document Every Accident, Error & Difficulty**: Include a dedicated section in each chapter explaining every mistake, error message, warning, or blocker encountered, why it happened, and exactly how it was fixed.

---

## Project Conventions (Starter Placeholders for Future Updates)

> [!TIP]
> Append additional rules under the categories below as the project evolves.

### Architecture & Module Boundaries
- *(Add rules here later — e.g., keeping business logic inside `src/rag/service.py` rather than CLI or FastAPI route handlers.)*

### Naming & Style Conventions
- *(Add rules here later — e.g., type annotations, Pydantic model conventions, formatting standards.)*

### Testing & Verification Requirements
- *(Add rules here later — e.g., offline mocking rules, minimum test coverage for new endpoints or retrieval changes.)*

### RAG Prompting, Grounding & Citation Rules
- *(Add rules here later — e.g., strictness rules for notes-first answers, citation formatting, fallback phrasing.)*
