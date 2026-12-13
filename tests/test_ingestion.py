"""Offline unit tests for Phase 2 PDF parsing, structure-aware chunking, and incremental sync."""

from pathlib import Path

import numpy as np
import pymupdf

from rag.config import Settings
from rag.ingestion import (
    chunk_pages,
    derive_doc_title,
    format_for_embedding,
    ingest_directory,
    parse_pdf,
)
from rag.models import ChunkRecord, ParsedPage


class _FakeEmbedder:
    """Deterministic lightweight embedder producing normalized 4D vectors without ONNX downloads."""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Encode each text into a deterministic unit float32 vector based on its length."""
        rows = []
        for idx, text in enumerate(texts):
            raw = np.array(
                [float(len(text)), float(idx + 1), 1.0, 0.5],
                dtype=np.float32,
            )
            rows.append(raw / np.linalg.norm(raw))
        return np.vstack(rows) if rows else np.empty((0, 4), dtype=np.float32)


class _FakeStore:
    """In-memory DocumentStore test double mimicking SQLite upsert and delete semantics."""

    def __init__(self) -> None:
        self._hashes: dict[str, str] = {}
        self._chunks: dict[str, list[ChunkRecord]] = {}
        self._next_doc_id = 1

    def list_document_hashes(self) -> dict[str, str]:
        """Return a shallow copy of stored {filename: sha256} entries."""
        return dict(self._hashes)

    def delete_document(self, filename: str) -> None:
        """Remove stored hash and chunks for a deleted or stale PDF."""
        self._hashes.pop(filename, None)
        self._chunks.pop(filename, None)

    def upsert_document(
        self,
        *,
        filename: str,
        title: str,
        sha256: str,
        page_count: int,
        chunks: list[ChunkRecord],
        embeddings: np.ndarray,
    ) -> int:
        """Store updated document hash and chunks while verifying embedding row alignment."""
        assert len(chunks) == len(embeddings)
        doc_id = self._next_doc_id
        self._next_doc_id += 1
        self._hashes[filename] = sha256
        self._chunks[filename] = chunks
        return doc_id

    def count_chunks(self) -> int:
        """Return total number of stored chunks across all indexed documents."""
        return sum(len(items) for items in self._chunks.values())


def _create_synthetic_pdf(
    path: Path,
    pages_spec: list[list[tuple[float, str, tuple[float, float]]]],
    *,
    meta_title: str = "",
) -> None:
    """Create a synthetic multi-page digital PDF at `path` using PyMuPDF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    if meta_title:
        doc.set_metadata({"title": meta_title})

    for items in pages_spec:
        page = doc.new_page(width=595, height=842)
        for font_size, text, pos in items:
            # Insert each block at explicit coordinates and font size to simulate slides/notes
            page.insert_text(pos, text, fontsize=font_size)

    doc.save(path)
    doc.close()


def test_derive_doc_title_prefers_meaningful_metadata_and_falls_back_to_filename() -> None:
    """Verify meaningful metadata titles win while generic placeholders fall back to filename."""
    pdf_path = Path("Week03_Informed_Search-Notes.pdf")

    assert derive_doc_title(pdf_path, {"title": "Lecture 3: Informed Search"}) == (
        "Lecture 3: Informed Search"
    )
    assert derive_doc_title(pdf_path, {"title": "Microsoft Word"}) == (
        "Week03 Informed Search Notes"
    )
    assert derive_doc_title(pdf_path, {"title": "  Untitled  "}) == (
        "Week03 Informed Search Notes"
    )
    assert derive_doc_title(pdf_path, None) == "Week03 Informed Search Notes"


def test_parse_pdf_extracts_headings_carries_forward_and_repairs_hyphenation(
    tmp_path: Path,
) -> None:
    """Verify two-pass heading detection, continuation carry-forward, and hyphenation repair."""
    pdf_path = tmp_path / "Lecture_02_Search.pdf"
    _create_synthetic_pdf(
        pdf_path,
        [
            # Page 1: large heading (20pt) + normal body (11pt) with soft hyphenation & compound term
            [
                (20.0, "A* Heuristic Search", (72, 72)),
                (
                    11.0,
                    "A heuristic is admis-\nsible if it never overestimates alpha-beta cost.",
                    (72, 120),
                ),
            ],
            # Page 2: continuation body text (11pt) with no heading -> should inherit Page 1 heading
            [
                (
                    11.0,
                    "With a consistent heuristic, A* expands nodes in non-decreasing f-order.",
                    (72, 72),
                ),
                (11.0, "2", (295, 800)),
            ],
        ],
        meta_title="PowerPoint Presentation",
    )

    doc_title, pages = parse_pdf(pdf_path)

    # Generic metadata title should fall back to cleaned filename
    assert doc_title == "Lecture 02 Search"
    assert [p.page_number for p in pages] == [1, 2]
    assert pages[0].heading == "A* Heuristic Search"
    # Continuation page 2 inherits page 1 heading rather than losing section context
    assert pages[1].heading == "A* Heuristic Search"
    # Soft line-break hyphenation repaired while preserving same-line 'alpha-beta'
    assert "admissible" in pages[0].text
    assert "alpha-beta" in pages[0].text


def test_chunk_pages_tracks_cross_page_spans_overlap_and_section_flushes() -> None:
    """Verify cross-page chunk spans, bounded overlap, and clean flushes on heading changes."""
    p1_para_a = "Sentence one about BFS queue behavior. " * 6
    p1_para_b = "Sentence two about BFS completeness. " * 6
    p2_para_a = "Sentence three continuing BFS on page two. " * 6
    p3_new_sec = "Minimax assumes an optimal adversary in zero-sum games."

    pages = [
        ParsedPage(page_number=1, text=f"{p1_para_a}\n\n{p1_para_b}", heading="Breadth-First Search"),
        ParsedPage(page_number=2, text=p2_para_a, heading="Breadth-First Search"),
        ParsedPage(page_number=3, text=p3_new_sec, heading="Adversarial Search"),
    ]

    chunks = chunk_pages(
        pages,
        doc_id=1,
        filename="Week02.pdf",
        doc_title="Week 02 Search",
        chunk_size_chars=520,
        chunk_overlap_chars=260,
    )

    assert len(chunks) >= 3
    # Same-section chunks should span into page 2 and share overlapping boundary paragraph
    bfs_chunks = [c for c in chunks if c.heading == "Breadth-First Search"]
    assert any(c.page_end == 2 for c in bfs_chunks)
    assert p1_para_b.strip() in bfs_chunks[0].content
    assert p1_para_b.strip() in bfs_chunks[1].content

    # Heading change on page 3 must start a clean chunk with zero BFS text bleeding in
    adv_chunks = [c for c in chunks if c.heading == "Adversarial Search"]
    assert len(adv_chunks) == 1
    assert adv_chunks[0].page_start == 3
    assert adv_chunks[0].page_end == 3
    assert "BFS" not in adv_chunks[0].content


def test_format_for_embedding_adds_document_and_section_headers() -> None:
    """Verify embedding formatting prepends document and section metadata without mutating content."""
    chunk = ChunkRecord(
        doc_id=1,
        filename="Week04_CSP.pdf",
        doc_title="Constraint Satisfaction Problems",
        chunk_index=0,
        page_start=5,
        page_end=5,
        heading="Arc Consistency (AC-3)",
        content="Time complexity: O(ed^3) where d is domain size.",
    )

    formatted = format_for_embedding(chunk)
    assert formatted.startswith(
        "Document: Constraint Satisfaction Problems\nSection: Arc Consistency (AC-3)\n\n"
    )
    assert chunk.content in formatted
    assert not chunk.content.startswith("Document:")


def test_ingest_directory_incremental_add_skip_update_force_and_delete(tmp_path: Path) -> None:
    """Verify incremental SHA-256 ingestion handles add, skip, modify, force, and delete."""
    pdf_dir = tmp_path / "pdfs"
    pdf_a = pdf_dir / "week01" / "Intro_AI.pdf"
    pdf_b = pdf_dir / "Search.pdf"

    _create_synthetic_pdf(
        pdf_a,
        [[(18.0, "Intelligent Agents", (72, 72)), (11.0, "PEAS framework defines task.", (72, 120))]],
    )
    _create_synthetic_pdf(
        pdf_b,
        [[(18.0, "Uninformed Search", (72, 72)), (11.0, "DFS uses a LIFO frontier stack.", (72, 120))]],
    )

    settings = Settings(_env_file=None, pdf_dir=pdf_dir)
    store = _FakeStore()
    embedder = _FakeEmbedder()

    # 1. Initial run adds both PDFs (including nested subfolder path)
    first = ingest_directory(pdf_dir, store, embedder, settings)
    assert (first.added, first.updated, first.skipped, first.removed) == (2, 0, 0, 0)
    assert first.total_chunks == 2
    assert "week01/Intro_AI.pdf" in store.list_document_hashes()

    # 2. Second run with unchanged files skips both
    second = ingest_directory(pdf_dir, store, embedder, settings)
    assert (second.added, second.updated, second.skipped, second.removed) == (0, 0, 2, 0)

    # 3. Modifying one PDF re-indexes only the changed file
    _create_synthetic_pdf(
        pdf_b,
        [
            [
                (18.0, "Uninformed Search", (72, 72)),
                (11.0, "BFS uses FIFO; DFS uses LIFO.", (72, 120)),
            ]
        ],
    )
    third = ingest_directory(pdf_dir, store, embedder, settings)
    assert (third.added, third.updated, third.skipped, third.removed) == (0, 1, 1, 0)

    # 4. Force flag re-indexes even unchanged PDFs
    forced = ingest_directory(pdf_dir, store, embedder, settings, force=True)
    assert (forced.added, forced.updated, forced.skipped, forced.removed) == (0, 2, 0, 0)

    # 5. Deleting a PDF from disk removes it cleanly from the store
    pdf_a.unlink()
    deleted = ingest_directory(pdf_dir, store, embedder, settings)
    assert (deleted.added, deleted.updated, deleted.skipped, deleted.removed) == (0, 0, 1, 1)
    assert deleted.total_chunks == 1


def test_ingest_directory_handles_empty_pdf_gracefully(tmp_path: Path) -> None:
    """Verify a blank PDF without extractable text is skipped without crashing or inserting chunks."""
    pdf_dir = tmp_path / "pdfs"
    blank_pdf = pdf_dir / "Scanned_Blank.pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open()
    doc.new_page()
    doc.save(blank_pdf)
    doc.close()

    settings = Settings(_env_file=None, pdf_dir=pdf_dir)
    store = _FakeStore()
    embedder = _FakeEmbedder()

    summary = ingest_directory(pdf_dir, store, embedder, settings)
    assert summary.added == 0
    assert summary.total_chunks == 0
    assert store.list_document_hashes() == {}
