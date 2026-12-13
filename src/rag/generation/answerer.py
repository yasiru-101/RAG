"""Citation-grounded answer generator using Claude Sonnet and Anthropic's native Citations API."""

from typing import Literal

import anthropic

from rag.config import Settings
from rag.generation.prompts import (
    FALLBACK_SENTINEL,
    FALLBACK_SYSTEM_PROMPT,
    GROUNDED_SYSTEM_PROMPT,
    PARTIAL_SENTINEL,
)
from rag.models import ChatTurn, ChunkRecord, CitationItem, RetrievedChunk


def format_page_label(page_start: int, page_end: int) -> str:
    """Format a 1-based page number ('p. 4') or cross-page span ('pp. 4-5')."""
    return f"p. {page_start}" if page_start == page_end else f"pp. {page_start}-{page_end}"


def _build_document_block(chunk: ChunkRecord) -> dict:
    """Build one Anthropic Citations-API `document` content block for a lecture chunk."""
    page_label = format_page_label(chunk.page_start, chunk.page_end)
    section = chunk.heading or "General"
    return {
        "type": "document",
        "source": {
            "type": "text",
            "media_type": "text/plain",
            "data": chunk.content,
        },
        # Title helps Claude distinguish files and pages in returned citation metadata
        "title": f"{chunk.filename} ({page_label})",
        "context": f"Course notes: {chunk.doc_title} | Section: {section}",
        # All document blocks in a grounded request must enable citations uniformly
        "citations": {"enabled": True},
    }


def _strip_sentinel(text: str) -> tuple[str, str | None]:
    """Strip any leading `[[FALLBACK]]` or `[[PARTIAL]]` sentinel and return `(cleaned, sentinel)`."""
    stripped = text.lstrip()
    for sentinel in (FALLBACK_SENTINEL, PARTIAL_SENTINEL):
        if stripped.startswith(sentinel):
            cleaned = stripped[len(sentinel) :].lstrip(" \n:")
            return cleaned, sentinel
    return text, None


def _build_history_messages(history: list[ChatTurn]) -> list[dict]:
    """Convert non-empty conversation turns into Anthropic `messages` payload entries."""
    return [
        {"role": turn.role, "content": turn.content}
        for turn in history
        if turn.content.strip()
    ]


class CitationAnswerer:
    """Generates answers grounded in retrieved lecture chunks or explicit general-AI fallback."""

    def __init__(self, client: anthropic.Anthropic, settings: Settings) -> None:
        """Bind Anthropic client and application settings."""
        self.client = client
        self.settings = settings

    def generate(
        self,
        *,
        question: str,
        history: list[ChatTurn],
        candidates: list[RetrievedChunk],
    ) -> tuple[
        str,
        Literal["notes", "partial", "general_fallback"],
        list[CitationItem],
        int,
    ]:
        """
        Generate an answer and return `(answer_text, grounding, citations, sources_considered)`.

        Applies a relevance gate on `max(dense_score)` before attaching lecture chunks,
        maps Anthropic native citation objects into deduplicated `[N]` markers, and strips
        internal sentinel tags to produce a deterministic `grounding` status.
        """
        max_dense = max((item.dense_score for item in candidates), default=0.0)
        # Bypass document attachment completely when the index is empty or notes score too low
        if not candidates or max_dense < self.settings.min_relevance_score:
            fallback_answer = self._generate_fallback(question=question, history=history)
            return fallback_answer, "general_fallback", [], 0

        messages = _build_history_messages(history)
        doc_blocks = [_build_document_block(item.chunk) for item in candidates]
        # Place citation-enabled documents ahead of the question inside the final user turn
        messages.append(
            {
                "role": "user",
                "content": [*doc_blocks, {"type": "text", "text": question}],
            }
        )

        response = self.client.messages.create(
            model=self.settings.claude_model,
            max_tokens=1500,
            system=GROUNDED_SYSTEM_PROMPT,
            messages=messages,
        )

        answer_text, citations = self._assemble_citations(response.content, candidates)
        clean_answer, sentinel = _strip_sentinel(answer_text)

        # Classify grounding deterministically so uncited answers never display as "notes"
        grounding: Literal["notes", "partial", "general_fallback"]
        if sentinel == FALLBACK_SENTINEL and not citations:
            grounding = "general_fallback"
        elif sentinel == PARTIAL_SENTINEL or (sentinel == FALLBACK_SENTINEL and citations):
            grounding = "partial"
        elif citations:
            grounding = "notes"
        else:
            grounding = "general_fallback"

        return clean_answer.strip(), grounding, citations, len(candidates)

    def _generate_fallback(self, *, question: str, history: list[ChatTurn]) -> str:
        """Generate a clearly labeled general AI explanation with zero document blocks."""
        messages = _build_history_messages(history)
        messages.append({"role": "user", "content": question})

        response = self.client.messages.create(
            model=self.settings.claude_model,
            max_tokens=1200,
            system=FALLBACK_SYSTEM_PROMPT,
            messages=messages,
        )
        return "".join(
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text"
        ).strip()

    def _assemble_citations(
        self,
        content_blocks: list,
        candidates: list[RetrievedChunk],
    ) -> tuple[str, list[CitationItem]]:
        """Walk response text blocks, assign `[N]` markers, and deduplicate CitationItems."""
        parts: list[str] = []
        citations: list[CitationItem] = []
        # Key by (document_index, cited_text) so repeated quotes reuse the same [N] badge
        seen_keys: dict[tuple[int, str], int] = {}

        for block in content_blocks:
            if getattr(block, "type", None) != "text":
                continue

            text_val = getattr(block, "text", "") or ""
            parts.append(text_val)
            block_citations = getattr(block, "citations", None) or []
            markers: list[str] = []

            for cit in block_citations:
                doc_idx = getattr(cit, "document_index", None)
                # Guard against missing or out-of-range indices from malformed responses
                if not isinstance(doc_idx, int) or not (0 <= doc_idx < len(candidates)):
                    continue

                cited_text = (getattr(cit, "cited_text", "") or "").strip()
                key = (doc_idx, cited_text)
                if key not in seen_keys:
                    chunk = candidates[doc_idx].chunk
                    new_index = len(citations) + 1
                    seen_keys[key] = new_index
                    citations.append(
                        CitationItem(
                            index=new_index,
                            filename=chunk.filename,
                            doc_title=chunk.doc_title,
                            page_start=chunk.page_start,
                            page_end=chunk.page_end,
                            heading=chunk.heading,
                            cited_text=cited_text or chunk.content[:240].strip(),
                            excerpt=chunk.content,
                        )
                    )

                marker = f"[{seen_keys[key]}]"
                if marker not in markers:
                    markers.append(marker)

            if markers:
                # Avoid inserting a double space if the text block already ends in whitespace
                prefix = "" if (not text_val or text_val[-1].isspace()) else " "
                parts.append(f"{prefix}{''.join(markers)}")

        return "".join(parts), citations
