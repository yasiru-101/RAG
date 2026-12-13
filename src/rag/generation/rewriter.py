"""Multi-turn follow-up query rewriter powered by Claude Haiku."""

import anthropic

from rag.config import Settings
from rag.generation.prompts import REWRITE_SYSTEM_PROMPT
from rag.models import ChatTurn


class QueryRewriter:
    """Rewrites follow-up student questions into standalone retrieval queries when history exists."""

    def __init__(self, client: anthropic.Anthropic, settings: Settings) -> None:
        """Bind Anthropic client and application settings."""
        self.client = client
        self.settings = settings

    def rewrite(self, question: str, history: list[ChatTurn]) -> tuple[str, str | None]:
        """
        Return `(search_query, rewritten_query_or_none)`.

        Skips the LLM rewrite call entirely on Turn 1 (empty history) to avoid
        unnecessary latency and API cost.
        """
        if not history:
            return question, None

        # Truncate long prior assistant turns so Haiku sees focused context at minimal token cost
        transcript_lines = [
            f"{turn.role.upper()}: {turn.content[:400]}"
            for turn in history
            if turn.content.strip()
        ]
        # Guard against histories composed solely of whitespace turns
        if not transcript_lines:
            return question, None

        transcript_lines.append(f"LATEST QUESTION: {question}")
        prompt = "\n".join(transcript_lines)

        # Anthropic Python SDK v2 (anthropic>=2.12) removed `temperature` from Messages.create
        response = self.client.messages.create(
            model=self.settings.claude_rewrite_model,
            max_tokens=120,
            system=REWRITE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )

        # Concatenate text blocks safely while ignoring non-text blocks if returned
        raw_text = "".join(
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text"
        ).strip()

        # Keep only the first non-empty line and strip accidental wrapping quotes from the LLM
        first_line = next((line.strip() for line in raw_text.splitlines() if line.strip()), "")
        cleaned = first_line.strip("\"'").strip()

        if not cleaned:
            return question, None
        return cleaned, cleaned
