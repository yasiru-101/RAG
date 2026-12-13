"""Digital PDF parser extracting reading-order text, headings, and 1-based page numbers."""

from pathlib import Path
import re
from statistics import median

import pymupdf

from rag.models import ParsedPage

# Generic metadata titles frequently embedded by Word/PowerPoint/LaTeX exports
_GENERIC_TITLES = {
    "untitled",
    "microsoft word",
    "powerpoint presentation",
    "slides",
    "document",
}


def derive_doc_title(pdf_path: Path, metadata: dict | None) -> str:
    """Return a clean document title from PDF metadata, falling back to the filename stem."""
    raw_title = (metadata or {}).get("title", "") or ""
    cleaned_meta = " ".join(raw_title.split()).strip()
    # Ignore empty, overly short, or generic exporter titles so filenames act as clear fallbacks
    if cleaned_meta and cleaned_meta.lower() not in _GENERIC_TITLES and len(cleaned_meta) >= 3:
        return cleaned_meta

    # Turn snake_case or kebab-case filenames (e.g., Week03_Informed_Search) into readable titles
    stem = re.sub(r"[_-]+", " ", pdf_path.stem)
    return " ".join(stem.split()).strip() or pdf_path.name


def _repair_hyphenation_and_whitespace(text: str) -> str:
    """Join line-wrap hyphenated words and normalize excessive blank lines."""
    # Rejoin soft line-break hyphenations (e.g. 'admis-\nsible') without altering 'alpha-beta'
    text = re.sub(r"([A-Za-z]{2,})-\n([a-z]{2,})", r"\1\2", text)
    # Collapse runs of 3+ newlines into paragraph breaks while keeping double newlines intact
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing whitespace per line so chunk comparisons and citations stay clean
    lines = [line.rstrip() for line in text.splitlines()]
    return "\n".join(lines).strip()


def _extract_page_blocks(page: pymupdf.Page) -> list[list[tuple[str, float]]]:
    """Extract reading-order text blocks as lists of (line_text, dominant_font_size)."""
    # sort=True orders multi-column slide/note text boxes top-to-bottom, left-to-right
    page_dict = page.get_text("dict", sort=True)
    extracted_blocks: list[list[tuple[str, float]]] = []

    for block in page_dict.get("blocks", []):
        # Skip image/drawing blocks (type != 0) because digital typed notes carry a text layer
        if block.get("type") != 0:
            continue

        block_lines: list[tuple[str, float]] = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            line_text = "".join(span.get("text", "") for span in spans).strip()
            if not line_text:
                continue

            # Weight font size by non-whitespace char count so tiny punctuation doesn't skew sizes
            weighted_sizes = [
                (float(span.get("size", 0.0)), len(span.get("text", "").strip()))
                for span in spans
                if span.get("text", "").strip()
            ]
            dominant_size = max(weighted_sizes, key=lambda item: item[1])[0] if weighted_sizes else 0.0
            block_lines.append((line_text, dominant_size))

        # Preserve block boundaries so paragraphs remain separated by double newlines
        if block_lines:
            extracted_blocks.append(block_lines)

    return extracted_blocks


def parse_pdf(pdf_path: Path) -> tuple[str, list[ParsedPage]]:
    """
    Parse a digital PDF into a clean document title and a list of 1-based ParsedPage objects.

    Uses a two-pass font-size heuristic to detect slide titles and section headings,
    carrying the latest heading forward onto continuation pages.
    """
    with pymupdf.open(pdf_path) as doc:
        doc_title = derive_doc_title(pdf_path, doc.metadata)
        raw_pages: list[tuple[int, list[list[tuple[str, float]]]]] = []
        all_sizes: list[float] = []

        # Pass 1: gather blocks and font sizes across the whole PDF to estimate body font size
        for page_num, page in enumerate(doc, start=1):
            blocks = _extract_page_blocks(page)
            if not blocks:
                continue
            raw_pages.append((page_num, blocks))
            for block in blocks:
                all_sizes.extend(size for _, size in block if size > 0)

    if not raw_pages:
        return doc_title, []

    body_size = median(all_sizes) if all_sizes else 11.0
    # Treat lines noticeably larger than median body text (>= 1.18x) as slide/section headings
    heading_threshold = body_size * 1.18

    parsed_pages: list[ParsedPage] = []
    last_heading: str | None = None

    # Pass 2: assign page headings (carrying forward across continuation pages) and clean text
    for page_num, blocks in raw_pages:
        page_heading: str | None = None
        for block in blocks:
            for line_text, size in block:
                # Ignore very short fragments, overly long paragraphs, and standalone page numbers
                if size >= heading_threshold and 3 <= len(line_text) <= 120 and not line_text.isdigit():
                    page_heading = line_text
                    break
            if page_heading:
                break

        if page_heading:
            last_heading = page_heading
        else:
            page_heading = last_heading

        # Join lines within each text block with single newlines and blocks with double newlines
        block_texts = ["\n".join(line_text for line_text, _ in block) for block in blocks]
        clean_text = _repair_hyphenation_and_whitespace("\n\n".join(block_texts))
        if clean_text:
            parsed_pages.append(
                ParsedPage(page_number=page_num, text=clean_text, heading=page_heading)
            )

    return doc_title, parsed_pages
