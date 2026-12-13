# Phase 2 — PDF Parsing, Structure-Aware Chunking & Incremental Ingestion

## Phase Goal & Prerequisites

Transform digital PDF lecture notes and slides dropped in `data/pdfs/` into clean, page-tracked, context-enriched chunks ready for embedding and hybrid indexing—while skipping unchanged PDFs automatically on repeat runs.

- **Prerequisite**: Phase 1 (`pymupdf`, `Settings`, `ParsedPage`, `ChunkRecord`, `IngestSummary`).
- **Outcome**: `src/rag/ingestion/pdf_parser.py`, `chunker.py`, and `pipeline.py` parse multi-page lecture PDFs with accurate 1-based page numbers, section headings, overlapping chunks, and SHA-256 incremental sync.

---

## Step 2.1: PDF Text & Heading Extraction (`src/rag/ingestion/pdf_parser.py`)

### What
Extract reading-order text, prominent slide/section headings, and 1-based page numbers from digital PDFs using PyMuPDF (`fitz`).

### Why
- **Reading Order on Slides**: PowerPoint, LaTeX, and Notion exports often use multi-column layouts or text boxes that extract out of order with naive text dumps. `page.get_text("dict", sort=True)` sorts blocks top-to-bottom, left-to-right and exposes font sizes per text span.
- **Heading Carry-Forward**: When a section heading (e.g., *"3.2 A\* Heuristic Search"*) sits on page 4 and its proof continues onto page 5, carrying forward the last detected heading ensures page 5 chunks still carry accurate section metadata for citations and retrieval.
- **Hyphenation Repair**: Academic PDFs frequently wrap words across lines with trailing hyphens (`admis-\nsible`). Rejoining them avoids broken tokens in embeddings and FTS5 keyword search.

### How to Implement
1. **Derive a clean document title (`derive_doc_title`)**: Check `doc.metadata["title"]`; ignore generic placeholders (`"untitled"`, `"microsoft word"`, `"powerpoint presentation"`, `"slides"`, `"document"`) or short strings (`< 3` chars). Otherwise, turn the filename stem (e.g., `Week03_Informed_Search`) into a readable title by replacing `_` and `-` with spaces.
2. **Two-pass extraction (`parse_pdf`)**:
   - **Pass 1 (Collect lines & font sizes)**: Iterate 1-based over pages (`enumerate(doc, start=1)`). For each text block (`block["type"] == 0`, skipping pure image blocks), combine spans per line and compute the dominant font size weighted by character count (so punctuation doesn't skew sizes). Record all positive font sizes across the PDF.
   - **Compute body baseline**: Take the statistical `median` of collected font sizes as the PDF's normal body font size (fallback `11.0`), and set `heading_threshold = body_size * 1.18`.
   - **Pass 2 (Detect headings & clean text)**: On each page, pick the first line whose font size meets `heading_threshold`, length is `3–120` chars, and content is not purely numeric (filtering out page numbers). Update `last_heading` if found, or carry forward `last_heading` onto continuation pages.
3. **Repair text (`_repair_hyphenation_and_whitespace`)**:
   - Join words split across a line break (`([A-Za-z]{2,})-\n([a-z]{2,})` → `\1\2`).
   - Collapse 3+ consecutive newlines down to `\n\n` while preserving paragraph breaks and stripping trailing spaces per line.
   - Skip empty pages and return `(doc_title, list[ParsedPage])`.

---

## Step 2.2: Structure-Aware Sliding Chunker (`src/rag/ingestion/chunker.py`)

### What
Split `ParsedPage` records into overlapping `ChunkRecord` objects (~1800 chars with 250-char overlap), tracking exact `(page_start, page_end)` spans across page breaks, and expose `format_for_embedding()` to prepend document and section context.

### Why
- **Cross-Page Continuity**: Chunking each page in isolation cuts explanations in half when a definition ends on page 4 and its example starts on page 5. Buffering paragraph segments tagged with their origin page preserves full concepts and emits accurate `pp. 4–5` citations.
- **Contextualized Slide Embeddings**: Lecture slides often contain short bullets like *"Space complexity: O(b^m)"* without repeating the algorithm's name. Prepending `Document: <doc_title>` and `Section: <heading>` to the string sent to the embedder anchors those bullets semantically, while keeping `chunk.content` clean for display and Claude's Citations API.

### How to Implement
1. **Recursive paragraph splitter (`_split_large_text`)**: If a single paragraph exceeds `chunk_size_chars` (`1800`), recursively split along prioritized boundaries: `\n\n` → `\n` → `. ` → `? ` → `! ` → `" "` → hard character slice (for unbroken tokens/URLs).
2. **Segment stream (`chunk_pages`)**: Flatten pages into `(page_number, heading, segment_text)` tuples, using `doc_title` when a page has no detected heading.
3. **Sliding buffer with heading awareness**:
   - Accumulate segments into a buffer while tracking total character length.
   - **Heading change**: If `heading` changes while the buffer is non-empty, flush the current chunk with **zero overlap** (`overlap_budget=0`) so stale text from the previous section never bleeds into the new section's chunk.
   - **Size overflow**: If adding the next segment exceeds `chunk_size_chars`, flush the current chunk and retain a trailing tail of segments totaling up to `chunk_overlap_chars` (`250`) to seed the next chunk.
   - On each flush, compute `page_start = min(page)` and `page_end = max(page)` across the buffered segments and assign sequential `chunk_index` values.
4. **Contextual embedding formatter (`format_for_embedding`)**: Return `Document: {chunk.doc_title}\nSection: {section}\n\n{chunk.content}` for the embedding model only.

---

## Step 2.3: SHA-256 Incremental Sync Pipeline (`src/rag/ingestion/pipeline.py`)

### What
Synchronize `data/pdfs/` with the SQLite store by hashing every discovered `*.pdf` with SHA-256, skipping unchanged files, re-indexing new or modified PDFs atomically, and removing deleted files.

### Why
- **Fast Weekly Updates**: As you add new lecture notes throughout the semester, `uv run rag ingest` only parses and embeds new or edited PDFs instead of re-embedding the entire module.
- **Clean Deletions**: Removing an outdated slide deck from `data/pdfs/` automatically deletes its rows from `documents`, `chunks`, and `chunks_fts` so students never receive citations to deleted files.

### How to Implement
1. **Ensure directory exists**: If `pdf_dir` does not exist yet, create it and return an empty `IngestSummary`.
2. **Discover & key by relative POSIX path**: Walk `pdf_dir.rglob("*.pdf")` sorted deterministically, using `path.relative_to(pdf_dir).as_posix()` as the unique `filename` key (cleanly supporting subfolders like `Week01/slides.pdf`).
3. **Compare against DB hashes (`store.list_document_hashes()`)**:
   - **Removed files** (`existing - discovered`): Call `store.delete_document(name)` and increment `summary.removed`.
   - **Unchanged files** (`prev_hash == file_hash and not force`): Increment `summary.skipped` and continue.
   - **New or modified files**: Run `parse_pdf(path)` (skipping gracefully if no extractable text pages exist), chunk via `chunk_pages()`, format embedding strings via `format_for_embedding()`, batch-embed via `embedder.embed_documents()`, and persist atomically via `store.upsert_document(...)`. Increment `summary.added` (if `prev_hash is None`) or `summary.updated`.
4. **Finalize report**: Populate `summary.total_chunks = store.count_chunks()` and `summary.elapsed_seconds`, then return `IngestSummary`.

---

## Phase 2 Verification Checklist

Create `tests/test_ingestion.py` using `pymupdf` to generate synthetic 2-page AI lecture PDFs inside `tmp_path` and run `uv run pytest tests/test_ingestion.py -v`:

1. **Heading & Page Extraction**: Verify a large-font heading on page 1 is captured and carried onto continuation page 2, and soft line-break hyphenation (`algo-\nrithm`) is repaired.
2. **Page-Span Tracking**: Verify content crossing page 1 → page 2 records `page_start=1` and `page_end=2`.
3. **Incremental Sync**: Confirm initial ingest reports `added=2`, immediate second run reports `skipped=2`, modifying one PDF reports `updated=1, skipped=1`, and deleting one PDF reports `removed=1`.
4. **Contextual Embedding Format**: Confirm `format_for_embedding()` prefixes `Document:` and `Section:` headers onto chunk text.
