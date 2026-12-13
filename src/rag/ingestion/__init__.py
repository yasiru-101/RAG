"""PDF ingestion package: parsing, structure-aware chunking, and incremental folder sync."""

# Re-export the public ingestion helpers and protocol interfaces for downstream layers
from rag.ingestion.chunker import chunk_pages, format_for_embedding
from rag.ingestion.pdf_parser import derive_doc_title, parse_pdf
from rag.ingestion.pipeline import DocumentEmbedder, DocumentStore, ingest_directory

__all__ = [
    "DocumentEmbedder",
    "DocumentStore",
    "chunk_pages",
    "derive_doc_title",
    "format_for_embedding",
    "ingest_directory",
    "parse_pdf",
]
