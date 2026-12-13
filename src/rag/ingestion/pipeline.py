"""SHA-256 incremental PDF folder synchronization pipeline."""

import hashlib
from pathlib import Path
import time
from typing import Protocol

import numpy as np

from rag.config import Settings
from rag.ingestion.chunker import chunk_pages, format_for_embedding
from rag.ingestion.pdf_parser import parse_pdf
from rag.models import ChunkRecord, IngestSummary


class DocumentEmbedder(Protocol):
    """Minimal embedding protocol decoupling Phase 2 ingestion from Phase 3's FastEmbedder."""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return an L2-normalized float32 matrix of shape (len(texts), dim)."""
        ...


class DocumentStore(Protocol):
    """Minimal storage protocol decoupling Phase 2 ingestion from Phase 3's SQLite store."""

    def list_document_hashes(self) -> dict[str, str]:
        """Return a mapping of {relative_filename: sha256_hex} for indexed PDFs."""
        ...

    def delete_document(self, filename: str) -> None:
        """Delete a document and cascade-remove its indexed chunks."""
        ...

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
        """Atomically replace a document's chunks and embeddings, returning doc_id."""
        ...

    def count_chunks(self) -> int:
        """Return total number of indexed chunks across all documents."""
        ...


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a PDF by streaming 64 KB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(65536):
            digest.update(block)
    return digest.hexdigest()


def ingest_directory(
    pdf_dir: Path,
    store: DocumentStore,
    embedder: DocumentEmbedder,
    settings: Settings,
    *,
    force: bool = False,
) -> IngestSummary:
    """
    Incrementally sync all PDFs under pdf_dir into the store.

    - Removed from disk -> deleted from store.
    - Unchanged SHA-256 (when force=False) -> skipped.
    - New or modified SHA-256 -> parsed, chunked, batch-embedded, and upserted atomically.
    """
    started = time.perf_counter()
    summary = IngestSummary()

    # Ensure the drop directory exists so first-time runs return a clean zero summary
    if not pdf_dir.exists():
        pdf_dir.mkdir(parents=True, exist_ok=True)
        summary.total_chunks = store.count_chunks()
        summary.elapsed_seconds = round(time.perf_counter() - started, 3)
        return summary

    # Key each PDF by relative POSIX path so subfolder organization (e.g., week01/) stays unique
    discovered = {
        path.relative_to(pdf_dir).as_posix(): path
        for path in sorted(pdf_dir.rglob("*.pdf"))
        if path.is_file()
    }
    existing_hashes = store.list_document_hashes()

    # 1. Remove documents that were deleted from pdf_dir
    for stale_name in sorted(set(existing_hashes) - set(discovered)):
        store.delete_document(stale_name)
        summary.removed += 1

    # 2. Skip unchanged files; parse, chunk, embed, and upsert new or modified PDFs
    for rel_name, pdf_path in discovered.items():
        file_hash = _sha256_file(pdf_path)
        prev_hash = existing_hashes.get(rel_name)

        if prev_hash == file_hash and not force:
            summary.skipped += 1
            continue

        doc_title, pages = parse_pdf(pdf_path)
        # Guard against scanned-only or blank PDFs with no extractable text layer
        if not pages:
            if prev_hash is not None:
                # If a previously valid PDF became empty/unreadable, remove stale chunks cleanly
                store.delete_document(rel_name)
                summary.removed += 1
            continue

        # Assign temporary doc_id=0; SQLite assigns the real primary key during upsert
        chunks = chunk_pages(
            pages,
            doc_id=0,
            filename=rel_name,
            doc_title=doc_title,
            chunk_size_chars=settings.chunk_size_chars,
            chunk_overlap_chars=settings.chunk_overlap_chars,
        )
        if not chunks:
            continue

        embedding_texts = [format_for_embedding(chunk) for chunk in chunks]
        vectors = embedder.embed_documents(embedding_texts)

        store.upsert_document(
            filename=rel_name,
            title=doc_title,
            sha256=file_hash,
            page_count=pages[-1].page_number,
            chunks=chunks,
            embeddings=vectors,
        )

        if prev_hash is None:
            summary.added += 1
        else:
            summary.updated += 1

    summary.total_chunks = store.count_chunks()
    summary.elapsed_seconds = round(time.perf_counter() - started, 3)
    return summary
