"""Offline unit tests for Phase 4 multi-turn query rewriting and Citations API generation."""

import inspect
from types import SimpleNamespace

import anthropic
from anthropic.types import CitationCharLocation, TextBlock

from rag.config import Settings
from rag.generation import (
    FALLBACK_SENTINEL,
    FALLBACK_SYSTEM_PROMPT,
    GROUNDED_SYSTEM_PROMPT,
    PARTIAL_SENTINEL,
    CitationAnswerer,
    QueryRewriter,
    format_page_label,
)
from rag.models import ChatTurn, ChunkRecord, RetrievedChunk


_MESSAGES_CREATE_SIG = inspect.signature(anthropic.resources.Messages.create)


class _StubMessagesAPI:
    """Queued mock for `client.messages.create(...)` that validates real SDK arguments."""

    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        """Validate kwargs against real Anthropic `Messages.create`, record, and return response."""
        # Fail tests immediately if any unsupported kwarg (e.g. removed `temperature`) is passed
        _MESSAGES_CREATE_SIG.bind(None, **kwargs)
        self.calls.append(kwargs)
        assert self._responses, "No more stubbed responses queued for messages.create"
        return self._responses.pop(0)


class _StubAnthropicClient:
    """Minimal Anthropic client test double exposing `.messages`."""

    def __init__(self, responses: list[object]) -> None:
        self.messages = _StubMessagesAPI(responses)


def _make_candidate(
    *,
    filename: str = "Week03_Search.pdf",
    doc_title: str = "Week 03 Search",
    page_start: int = 4,
    page_end: int = 4,
    heading: str = "A* Search",
    content: str = "A* is optimal when the heuristic is consistent.",
    dense_score: float = 0.82,
    rrf_score: float = 0.032,
) -> RetrievedChunk:
    """Build a RetrievedChunk test fixture."""
    return RetrievedChunk(
        chunk=ChunkRecord(
            id=1,
            doc_id=1,
            filename=filename,
            doc_title=doc_title,
            chunk_index=0,
            page_start=page_start,
            page_end=page_end,
            heading=heading,
            content=content,
        ),
        rrf_score=rrf_score,
        dense_score=dense_score,
        bm25_rank=1,
    )


def test_query_rewriter_skips_turn_one_with_zero_api_calls() -> None:
    """Verify Turn 1 (empty history) returns the original question without calling Claude Haiku."""
    settings = Settings(_env_file=None)
    client = _StubAnthropicClient(responses=[])
    rewriter = QueryRewriter(client=client, settings=settings)

    search_query, rewritten = rewriter.rewrite("What is A* search?", history=[])

    assert search_query == "What is A* search?"
    assert rewritten is None
    assert client.messages.calls == []


def test_query_rewriter_rewrites_followup_strips_quotes_and_falls_back_on_blank() -> None:
    """Verify Turn 2 invokes Haiku, strips quotes/extra lines, and handles blank responses safely."""
    settings = Settings(_env_file=None)
    client = _StubAnthropicClient(
        responses=[
            SimpleNamespace(
                content=[
                    TextBlock(
                        type="text",
                        text='"concrete example of A* heuristic search"\nignored second line',
                    )
                ]
            ),
            SimpleNamespace(content=[TextBlock(type="text", text='   ""   ')]),
        ]
    )
    rewriter = QueryRewriter(client=client, settings=settings)
    history = [
        ChatTurn(role="user", content="Explain A* search."),
        ChatTurn(role="assistant", content="A* combines path cost g(n) and heuristic h(n)."),
    ]

    search_query, rewritten = rewriter.rewrite("Give me an example of that", history=history)
    assert search_query == "concrete example of A* heuristic search"
    assert rewritten == "concrete example of A* heuristic search"
    assert len(client.messages.calls) == 1
    assert client.messages.calls[0]["model"] == settings.claude_rewrite_model
    assert "LATEST QUESTION: Give me an example of that" in (
        client.messages.calls[0]["messages"][0]["content"]
    )

    # Blank / quote-only LLM response must safely revert to original question
    fallback_query, fallback_rewritten = rewriter.rewrite("What about space?", history=history)
    assert fallback_query == "What about space?"
    assert fallback_rewritten is None


def test_citation_answerer_maps_and_deduplicates_native_citations() -> None:
    """Verify Anthropic document blocks, citation deduplication, and inline [N] markers."""
    settings = Settings(_env_file=None, min_relevance_score=0.40)
    cand0 = _make_candidate(
        filename="Week03_Search.pdf",
        doc_title="Week 03 Search",
        page_start=4,
        page_end=5,
        heading="A* Optimality",
        content="A* is optimal for tree search if h(n) is admissible.",
        dense_score=0.85,
    )
    cand1 = _make_candidate(
        filename="Week03_Search.pdf",
        doc_title="Week 03 Search",
        page_start=6,
        page_end=6,
        heading="A* Consistency",
        content="A consistent heuristic guarantees graph-search optimality.",
        dense_score=0.78,
    )

    # Return real Anthropic SDK TextBlock + CitationCharLocation models including:
    # - doc 0 cited twice with identical text (should reuse [1])
    # - out-of-range doc index 99 (should be ignored safely)
    # - doc 1 cited cleanly (should become [2])
    response = SimpleNamespace(
        content=[
            TextBlock(
                type="text",
                text="A* is optimal on trees when h(n) is admissible.",
                citations=[
                    CitationCharLocation(
                        type="char_location",
                        cited_text="A* is optimal for tree search if h(n) is admissible.",
                        document_index=0,
                        document_title="Week03_Search.pdf (pp. 4-5)",
                        start_char_index=0,
                        end_char_index=50,
                    ),
                    CitationCharLocation(
                        type="char_location",
                        cited_text="A* is optimal for tree search if h(n) is admissible.",
                        document_index=0,
                        document_title="Week03_Search.pdf (pp. 4-5)",
                        start_char_index=0,
                        end_char_index=50,
                    ),
                    CitationCharLocation(
                        type="char_location",
                        cited_text="Invalid index quote",
                        document_index=99,
                        document_title="Missing",
                        start_char_index=0,
                        end_char_index=10,
                    ),
                ],
            ),
            TextBlock(
                type="text",
                text="\nFor graph search, consistency is required.",
                citations=[
                    CitationCharLocation(
                        type="char_location",
                        cited_text="A consistent heuristic guarantees graph-search optimality.",
                        document_index=1,
                        document_title="Week03_Search.pdf (p. 6)",
                        start_char_index=0,
                        end_char_index=56,
                    )
                ],
            ),
        ]
    )

    client = _StubAnthropicClient(responses=[response])
    answerer = CitationAnswerer(client=client, settings=settings)

    answer, grounding, citations, considered = answerer.generate(
        question="When is A* optimal?",
        history=[ChatTurn(role="user", content="Prior question"), ChatTurn(role="assistant", content="Prior reply")],
        candidates=[cand0, cand1],
    )

    assert grounding == "notes"
    assert considered == 2
    assert answer == (
        "A* is optimal on trees when h(n) is admissible. [1]\n"
        "For graph search, consistency is required. [2]"
    )
    assert len(citations) == 2
    assert citations[0].index == 1
    assert citations[0].page_start == 4 and citations[0].page_end == 5
    assert citations[0].cited_text == "A* is optimal for tree search if h(n) is admissible."
    assert citations[1].index == 2
    assert citations[1].heading == "A* Consistency"

    # Verify outgoing Anthropic request payload structure
    req = client.messages.calls[0]
    assert req["model"] == settings.claude_model
    assert req["system"] == GROUNDED_SYSTEM_PROMPT
    final_user_content = req["messages"][-1]["content"]
    assert final_user_content[0]["type"] == "document"
    assert final_user_content[0]["citations"] == {"enabled": True}
    assert final_user_content[0]["title"] == "Week03_Search.pdf (pp. 4-5)"
    assert final_user_content[1]["title"] == "Week03_Search.pdf (p. 6)"
    assert final_user_content[2] == {"type": "text", "text": "When is A* optimal?"}


def test_citation_answerer_low_relevance_and_empty_candidates_trigger_fallback() -> None:
    """Verify empty retrieval or sub-threshold dense_score triggers fallback without document blocks."""
    settings = Settings(_env_file=None, min_relevance_score=0.40)
    fallback_msg = (
        "This topic wasn't found in your uploaded lecture notes. "
        "Here is a general AI explanation:\nTransformers use self-attention."
    )
    client = _StubAnthropicClient(
        responses=[
            SimpleNamespace(content=[TextBlock(type="text", text=fallback_msg)]),
            SimpleNamespace(content=[TextBlock(type="text", text=fallback_msg)]),
        ]
    )
    answerer = CitationAnswerer(client=client, settings=settings)

    # Case 1: empty candidate list (e.g. no PDFs indexed yet)
    ans1, g1, cits1, count1 = answerer.generate(
        question="What is self-attention?",
        history=[],
        candidates=[],
    )
    assert (g1, cits1, count1) == ("general_fallback", [], 0)
    assert "Transformers use self-attention" in ans1

    # Case 2: retrieved chunk scores below min_relevance_score (0.25 < 0.40)
    weak_cand = _make_candidate(dense_score=0.25)
    ans2, g2, cits2, count2 = answerer.generate(
        question="What is self-attention?",
        history=[],
        candidates=[weak_cand],
    )
    assert (g2, cits2, count2) == ("general_fallback", [], 0)
    assert "Transformers use self-attention" in ans2

    # Both fallback requests must use FALLBACK_SYSTEM_PROMPT and attach zero document blocks
    for call in client.messages.calls:
        assert call["system"] == FALLBACK_SYSTEM_PROMPT
        assert isinstance(call["messages"][-1]["content"], str)


def test_citation_answerer_handles_fallback_partial_and_uncited_sentinels() -> None:
    """Verify sentinel stripping and deterministic grounding classification across edge cases."""
    settings = Settings(_env_file=None, min_relevance_score=0.40)
    cand = _make_candidate(dense_score=0.75)

    client = _StubAnthropicClient(
        responses=[
            # 1. Grounded call where Claude emits [[FALLBACK]] with zero citations
            SimpleNamespace(
                content=[
                    TextBlock(
                        type="text",
                        text=f"{FALLBACK_SENTINEL} Not in notes. General AI explanation.",
                        citations=None,
                    )
                ]
            ),
            # 2. Grounded call where Claude emits [[PARTIAL]] alongside a verified citation
            SimpleNamespace(
                content=[
                    TextBlock(
                        type="text",
                        text=f"{PARTIAL_SENTINEL}\nFrom notes: A* uses h(n).",
                        citations=[
                            CitationCharLocation(
                                type="char_location",
                                cited_text="A* is optimal when the heuristic is consistent.",
                                document_index=0,
                                document_title="Week03_Search.pdf (p. 4)",
                                start_char_index=0,
                                end_char_index=46,
                            )
                        ],
                    )
                ]
            ),
            # 3. Grounded call with NO sentinel and NO citations -> safe general_fallback
            SimpleNamespace(
                content=[TextBlock(type="text", text="General answer without quotes.", citations=[])]
            ),
        ]
    )
    answerer = CitationAnswerer(client=client, settings=settings)

    ans1, g1, cits1, _ = answerer.generate(question="Q1", history=[], candidates=[cand])
    assert g1 == "general_fallback"
    assert cits1 == []
    assert FALLBACK_SENTINEL not in ans1
    assert ans1 == "Not in notes. General AI explanation."

    ans2, g2, cits2, _ = answerer.generate(question="Q2", history=[], candidates=[cand])
    assert g2 == "partial"
    assert len(cits2) == 1
    assert PARTIAL_SENTINEL not in ans2
    assert ans2 == "From notes: A* uses h(n). [1]"

    ans3, g3, cits3, _ = answerer.generate(question="Q3", history=[], candidates=[cand])
    assert g3 == "general_fallback"
    assert cits3 == []
    assert ans3 == "General answer without quotes."


def test_format_page_label_single_and_span() -> None:
    """Verify page formatting handles single pages and multi-page spans cleanly."""
    assert format_page_label(4, 4) == "p. 4"
    assert format_page_label(4, 5) == "pp. 4-5"
