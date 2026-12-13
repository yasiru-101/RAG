"""Structure-aware sliding chunker with cross-page span tracking and slide context headers."""

import re

from rag.models import ChunkRecord, ParsedPage


def _split_large_text(text: str, max_chars: int) -> list[str]:
    """Recursively split an oversized block along structural boundaries down to max_chars."""
    if len(text) <= max_chars:
        return [text]

    # Try strongest structural boundaries first; sentence punctuation stays attached on split
    separators = [
        ("\n\n", False),
        ("\n", False),
        (". ", True),
        ("? ", True),
        ("! ", True),
        (" ", False),
    ]
    for sep, keep_punct in separators:
        if sep not in text:
            continue

        raw_parts = text.split(sep)
        # Re-attach sentence-ending punctuation ('.', '?', '!') to the left fragment
        parts: list[str] = []
        for idx, raw_part in enumerate(raw_parts):
            piece = f"{raw_part}{sep[0]}" if keep_punct and idx < len(raw_parts) - 1 else raw_part
            if piece.strip():
                parts.append(piece.strip())

        joiner = " " if keep_punct else sep
        grouped: list[str] = []
        current = ""
        for part in parts:
            candidate = f"{current}{joiner}{part}" if current else part
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    grouped.append(current.strip())
                # Recurse when a single fragment still exceeds the max chunk limit
                if len(part) > max_chars:
                    grouped.extend(_split_large_text(part, max_chars))
                    current = ""
                else:
                    current = part
        if current.strip():
            grouped.append(current.strip())
        if len(grouped) > 1 or (grouped and len(grouped[0]) <= max_chars):
            return grouped

    # Final hard character slice for unbroken strings (e.g., long URLs or base64 blobs)
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def chunk_pages(
    pages: list[ParsedPage],
    *,
    doc_id: int,
    filename: str,
    doc_title: str,
    chunk_size_chars: int = 1800,
    chunk_overlap_chars: int = 250,
) -> list[ChunkRecord]:
    """
    Convert ParsedPage objects into overlapping ChunkRecord objects with exact page spans.

    Flushes cleanly without overlap whenever the section heading changes so unrelated
    topics do not bleed into one another, while retaining overlap across page breaks
    within the same section.
    """
    if not pages:
        return []

    # Break every page into paragraph-sized (page_number, heading, text) segments
    segments: list[tuple[int, str, str]] = []
    for page in pages:
        heading = page.heading or doc_title
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", page.text) if p.strip()]
        for para in paragraphs:
            for piece in _split_large_text(para, chunk_size_chars):
                segments.append((page.page_number, heading, piece))

    if not segments:
        return []

    chunks: list[ChunkRecord] = []
    buf: list[tuple[int, str, str]] = []
    buf_len = 0
    current_heading = segments[0][1]

    def _flush(overlap_budget: int) -> list[tuple[int, str, str]]:
        """Emit the buffered segments as a ChunkRecord and return trailing overlap segments."""
        if not buf:
            return []
        content = "\n\n".join(seg_text for _, _, seg_text in buf).strip()
        if content:
            chunks.append(
                ChunkRecord(
                    doc_id=doc_id,
                    filename=filename,
                    doc_title=doc_title,
                    chunk_index=len(chunks),
                    page_start=min(p for p, _, _ in buf),
                    page_end=max(p for p, _, _ in buf),
                    heading=current_heading,
                    content=content,
                )
            )
        if overlap_budget <= 0:
            return []

        # Walk backward to retain up to overlap_budget characters; never re-emit the entire buffer
        tail: list[tuple[int, str, str]] = []
        tail_chars = 0
        for item in reversed(buf):
            item_len = len(item[2])
            if tail_chars + item_len > overlap_budget:
                break
            tail.insert(0, item)
            tail_chars += item_len
        return tail

    for page_num, heading, seg_text in segments:
        heading_changed = heading != current_heading and bool(buf)
        # Account for the '\n\n' separator (2 chars) when joining onto a non-empty buffer
        would_overflow = buf_len + len(seg_text) + (2 if buf else 0) > chunk_size_chars

        if heading_changed:
            # Reset overlap at heading boundaries so stale section context does not leak forward
            buf = _flush(overlap_budget=0)
            buf_len = 0
            current_heading = heading
        elif would_overflow and buf:
            buf = _flush(overlap_budget=chunk_overlap_chars)
            buf_len = sum(len(t) for _, _, t in buf) + max(0, (len(buf) - 1) * 2)

        buf.append((page_num, heading, seg_text))
        buf_len += len(seg_text) + (2 if len(buf) > 1 else 0)

    _flush(overlap_budget=0)
    return chunks


def format_for_embedding(chunk: ChunkRecord) -> str:
    """Prepend document and section context so terse lecture-slide bullets embed accurately."""
    section = chunk.heading or "General"
    return f"Document: {chunk.doc_title}\nSection: {section}\n\n{chunk.content}"
