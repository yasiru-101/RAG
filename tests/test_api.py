"""Offline end-to-end tests for Phase 5 RAGService, FastAPI endpoints, and CLI parser."""

import inspect
from pathlib import Path
from types import SimpleNamespace

import anthropic
from anthropic.types import CitationCharLocation, TextBlock
from fastapi.testclient import TestClient
import httpx
import numpy as np
import pymupdf

from rag.api import create_app
from rag.api.rate_limit import InMemoryRateLimiter
from rag.cli import build_parser
from rag.config import Settings
from rag.generation import (
    FALLBACK_SYSTEM_PROMPT,
    GROUNDED_SYSTEM_PROMPT,
    CitationAnswerer,
    QueryRewriter,
)
from rag.retrieval import SQLiteRAGStore
from rag.service import RAGService


class _TopicEmbedder:
    """Deterministic unit-norm embedder mapping AI search terms cleanly offline."""

    def _encode(self, text: str) -> np.ndarray:
        """Map search vs. unrelated text onto orthogonal 3D axes."""
        low = text.lower()
        search_hits = sum(
            1 for kw in ("a*", "search", "heuristic", "admissible", "optimal") if kw in low
        )
        vec = np.array(
            [float(search_hits), 0.1 if search_hits else 1.0, 0.2],
            dtype=np.float32,
        )
        return (vec / np.linalg.norm(vec)).astype(np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of chunk strings into an L2-normalized float32 matrix."""
        if not texts:
            return np.empty((0, 3), dtype=np.float32)
        return np.vstack([self._encode(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        """Embed one query string into a normalized 1D float32 vector."""
        return self._encode(query)


_MESSAGES_CREATE_SIG = inspect.signature(anthropic.resources.Messages.create)


class _StubMessages:
    """Simple queued mock for `client.messages.create(...)` validating real SDK arguments."""

    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        """Validate kwargs against `Messages.create`, record them, and return queued response."""
        # Guard offline tests against passing removed or invalid Anthropic SDK parameters
        _MESSAGES_CREATE_SIG.bind(None, **kwargs)
        self.calls.append(kwargs)
        assert self._responses, "Unexpected extra call to client.messages.create"
        nxt = self._responses.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


class _StubClient:
    """Minimal Anthropic client stub exposing `.messages`."""

    def __init__(self, responses: list[object]) -> None:
        self.messages = _StubMessages(responses)


def _create_sample_lecture_pdf(pdf_dir: Path) -> None:
    """Write a synthetic 1-page AI lecture PDF into `pdf_dir` via PyMuPDF."""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), "Informed Search: A*", fontsize=20)
    page.insert_text(
        (72, 120),
        "A* search uses f(n) = g(n) + h(n) and is optimal when h(n) is admissible.",
        fontsize=11,
    )
    doc.save(pdf_dir / "Week03_Search.pdf")
    doc.close()


def _build_test_service(
    tmp_path: Path,
    *,
    responses: list[object] | None = None,
    api_key: str = "sk-ant-test",
    with_generators: bool = True,
) -> RAGService:
    """Create a synthetic PDF corpus, ingest it into SQLite, and return an isolated RAGService."""
    pdf_dir = tmp_path / "pdfs"
    db_path = tmp_path / "rag.db"
    _create_sample_lecture_pdf(pdf_dir)

    settings = Settings(
        _env_file=None,
        anthropic_api_key=api_key,
        pdf_dir=pdf_dir,
        db_path=db_path,
        min_relevance_score=0.40,
        cors_origins=["https://course.uni.edu"],
    )
    store = SQLiteRAGStore(db_path)
    embedder = _TopicEmbedder()

    if with_generators:
        stub_client = _StubClient(responses or [])
        rewriter = QueryRewriter(client=stub_client, settings=settings)
        answerer = CitationAnswerer(client=stub_client, settings=settings)
    else:
        rewriter = None
        answerer = None

    service = RAGService(
        settings=settings,
        store=store,
        embedder=embedder,
        rewriter=rewriter,
        answerer=answerer,
    )
    service.ingest()
    return service


def test_ui_health_and_documents_endpoints(tmp_path: Path) -> None:
    """Verify GET /, GET /api/health, and GET /api/documents report indexed state and UI."""
    service = _build_test_service(tmp_path)
    try:
        app = create_app(service=service)
        with TestClient(app) as client:
            ui_res = client.get("/")
            assert ui_res.status_code == 200
            assert "askRAG" in ui_res.text

            health_res = client.get("/api/health")
            assert health_res.status_code == 200
            assert health_res.json() == {
                "status": "ok",
                "documents": 1,
                "chunks": 1,
                "api_key_configured": True,
            }

            docs_res = client.get("/api/documents")
            assert docs_res.status_code == 200
            docs = docs_res.json()
            assert len(docs) == 1
            assert docs[0]["filename"] == "Week03_Search.pdf"
            assert docs[0]["page_count"] == 1
    finally:
        service.close()


def test_chat_multi_turn_citations_and_session_reset(tmp_path: Path) -> None:
    """Verify Turn 1 citations, Turn 2 rewriting in same session, and DELETE session reset."""
    quoted = "A* search uses f(n) = g(n) + h(n) and is optimal when h(n) is admissible."
    service = _build_test_service(
        tmp_path,
        responses=[
            # Turn 1: answer directly (rewriter skipped on empty history)
            SimpleNamespace(
                content=[
                    TextBlock(
                        type="text",
                        text="A* is optimal when its heuristic h(n) is admissible.",
                        citations=[
                            CitationCharLocation(
                                type="char_location",
                                cited_text=quoted,
                                document_index=0,
                                document_title="Week03_Search.pdf (p. 1)",
                                start_char_index=0,
                                end_char_index=len(quoted),
                            )
                        ],
                    )
                ]
            ),
            # Turn 2: Haiku rewriter response
            SimpleNamespace(content=[TextBlock(type="text", text="A* search admissible heuristic example")]),
            # Turn 2: Sonnet grounded answer response
            SimpleNamespace(
                content=[
                    TextBlock(
                        type="text",
                        text="For example, straight-line distance is admissible for A*.",
                        citations=[
                            CitationCharLocation(
                                type="char_location",
                                cited_text=quoted,
                                document_index=0,
                                document_title="Week03_Search.pdf (p. 1)",
                                start_char_index=0,
                                end_char_index=len(quoted),
                            )
                        ],
                    )
                ]
            ),
            # Turn 3 (after DELETE session): rewriter skipped again, goes straight to answerer
            SimpleNamespace(
                content=[
                    TextBlock(
                        type="text",
                        text="A* evaluates f(n) = g(n) + h(n).",
                        citations=[
                            CitationCharLocation(
                                type="char_location",
                                cited_text=quoted,
                                document_index=0,
                                document_title="Week03_Search.pdf (p. 1)",
                                start_char_index=0,
                                end_char_index=len(quoted),
                            )
                        ],
                    )
                ]
            ),
        ],
    )
    try:
        app = create_app(service=service)
        with TestClient(app) as client:
            # Turn 1: no session_id supplied -> server mints UUID and skips rewriter
            res1 = client.post("/api/chat", json={"question": "When is A* optimal?"})
            assert res1.status_code == 200
            body1 = res1.json()
            sid = body1["session_id"]
            assert sid
            assert body1["grounding"] == "notes"
            assert body1["rewritten_query"] is None
            assert "[1]" in body1["answer"]
            assert body1["citations"][0]["filename"] == "Week03_Search.pdf"
            assert body1["citations"][0]["cited_text"] == quoted

            # Turn 2: reuse session_id -> Haiku rewrites follow-up question
            res2 = client.post(
                "/api/chat",
                json={"question": "Give me an example of that", "session_id": sid},
            )
            assert res2.status_code == 200
            body2 = res2.json()
            assert body2["session_id"] == sid
            assert body2["rewritten_query"] == "A* search admissible heuristic example"
            assert body2["grounding"] == "notes"

            # Reset session via DELETE -> subsequent turn must have empty history again
            del_res = client.delete(f"/api/sessions/{sid}")
            assert del_res.status_code == 200
            assert del_res.json() == {"status": "cleared", "session_id": sid}

            res3 = client.post(
                "/api/chat",
                json={"question": "What formula does A* use?", "session_id": sid},
            )
            assert res3.status_code == 200
            assert res3.json()["rewritten_query"] is None
    finally:
        service.close()


def test_chat_general_fallback_and_validation_errors(tmp_path: Path) -> None:
    """Verify low-relevance fallback, blank-question HTTP 400, and missing-API-key HTTP 400."""
    # Case 1: unrelated query falls below min_relevance_score -> general_fallback
    service = _build_test_service(
        tmp_path / "svc1",
        responses=[
            SimpleNamespace(
                content=[
                    TextBlock(
                        type="text",
                        text="This topic wasn't found in your uploaded lecture notes. Transformers use attention.",
                    )
                ]
            )
        ],
    )
    try:
        app = create_app(service=service)
        with TestClient(app) as client:
            fb_res = client.post("/api/chat", json={"question": "Explain transformer self-attention"})
            assert fb_res.status_code == 200
            fb_body = fb_res.json()
            assert fb_body["grounding"] == "general_fallback"
            assert fb_body["citations"] == []
            assert fb_body["sources_considered"] == 0

            # Whitespace-only question passes FastAPI min_length=1 but triggers ValueError -> 400
            blank_res = client.post("/api/chat", json={"question": "   "})
            assert blank_res.status_code == 400
    finally:
        service.close()

    # Case 2: lazy generator creation without ANTHROPIC_API_KEY returns clean HTTP 400
    nokey_service = _build_test_service(
        tmp_path / "svc2",
        api_key="",
        with_generators=False,
    )
    try:
        app2 = create_app(service=nokey_service)
        with TestClient(app2) as client2:
            health = client2.get("/api/health").json()
            assert health["api_key_configured"] is False

            err_res = client2.post("/api/chat", json={"question": "What is A*?"})
            assert err_res.status_code == 400
            assert "ANTHROPIC_API_KEY" in err_res.json()["detail"]
    finally:
        nokey_service.close()


def test_cli_parser_subcommands() -> None:
    """Verify CLI parser recognizes ingest, status, ask, and serve flags accurately."""
    parser = build_parser()

    ingest_args = parser.parse_args(["ingest", "--dir", "custom_pdfs", "--force"])
    assert ingest_args.command == "ingest"
    assert ingest_args.dir == "custom_pdfs"
    assert ingest_args.force is True

    status_args = parser.parse_args(["status"])
    assert status_args.command == "status"

    ask_args = parser.parse_args(["ask", "What is BFS?", "--session", "abc-123"])
    assert ask_args.command == "ask"
    assert ask_args.question == "What is BFS?"
    assert ask_args.session == "abc-123"

    serve_args = parser.parse_args(["serve", "--host", "0.0.0.0", "--port", "9000", "--reload"])
    assert serve_args.command == "serve"
    assert serve_args.host == "0.0.0.0"
    assert serve_args.port == 9000
    assert serve_args.reload is True


def test_chat_surfaces_anthropic_api_errors_cleanly(tmp_path: Path) -> None:
    """Verify Anthropic APIError/APIStatusError returns readable HTTP status instead of 500."""
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    resp = httpx.Response(status_code=404, request=req)
    service = _build_test_service(
        tmp_path,
        responses=[
            anthropic.NotFoundError(
                message="model: claude-sonnet-5-5 not found",
                response=resp,
                body={"error": {"message": "model: claude-sonnet-5-5 not found"}},
            ),
            anthropic.APIConnectionError(request=req),
        ],
    )
    try:
        app = create_app(service=service)
        with TestClient(app) as client:
            res_404 = client.post("/api/chat", json={"question": "What is A*?"})
            assert res_404.status_code == 404
            assert "Anthropic API error (404)" in res_404.json()["detail"]

            res_502 = client.post("/api/chat", json={"question": "What is A*?"})
            assert res_502.status_code == 502
            assert "Anthropic API error:" in res_502.json()["detail"]
    finally:
        service.close()


def test_ui_includes_markdown_katex_and_prompt_math_instructions(tmp_path: Path) -> None:
    """Verify UI renders Markdown + KaTeX safely and prompts instruct standard LaTeX math."""
    service = _build_test_service(tmp_path)
    try:
        app = create_app(service=service)
        with TestClient(app) as client:
            html = client.get("/").text
            # Ensure Markdown parser, XSS sanitizer, KaTeX math renderer, and natural sorting exist
            assert "katex" in html
            assert "marked" in html
            assert "DOMPurify" in html
            assert "renderMarkdownWithMath" in html
            assert "numeric: true" in html
            assert "askRAG" in html
    finally:
        service.close()

    # Both grounded and fallback system prompts must instruct standard LaTeX delimiters
    assert "$...$" in GROUNDED_SYSTEM_PROMPT
    assert "$$...$$" in GROUNDED_SYSTEM_PROMPT
    assert "$...$" in FALLBACK_SYSTEM_PROMPT
    assert "$$...$$" in FALLBACK_SYSTEM_PROMPT


def test_chat_rate_limiting_per_client_ip(tmp_path: Path) -> None:
    """Verify per-IP rate limiting blocks abusive bursts with HTTP 429 + Retry-After."""
    quoted = "A* search uses f(n) = g(n) + h(n) and is optimal when h(n) is admissible."
    reply = SimpleNamespace(
        content=[
            TextBlock(
                type="text",
                text="A* uses g(n) + h(n).",
                citations=[
                    CitationCharLocation(
                        type="char_location",
                        cited_text=quoted,
                        document_index=0,
                        document_title="Week03_Search.pdf (p. 1)",
                        start_char_index=0,
                        end_char_index=len(quoted),
                    )
                ],
            )
        ]
    )
    # Build service with a tight rate limit of 2 requests/min for deterministic testing
    pdf_dir = tmp_path / "pdfs"
    db_path = tmp_path / "rag.db"
    _create_sample_lecture_pdf(pdf_dir)
    settings = Settings(
        _env_file=None,
        anthropic_api_key="sk-ant-test",
        pdf_dir=pdf_dir,
        db_path=db_path,
        rate_limit_per_minute=2,
    )
    store = SQLiteRAGStore(db_path)
    stub = _StubClient([reply, reply, reply])
    service = RAGService(
        settings=settings,
        store=store,
        embedder=_TopicEmbedder(),
        rewriter=QueryRewriter(client=stub, settings=settings),
        answerer=CitationAnswerer(client=stub, settings=settings),
    )
    service.ingest()

    try:
        app = create_app(service=service)
        with TestClient(app) as client:
            # First two requests from IP A succeed; third is blocked with HTTP 429
            headers_a = {"X-Forwarded-For": "203.0.113.10, 10.0.0.1"}
            assert client.post("/api/chat", json={"question": "What is A*?"}, headers=headers_a).status_code == 200
            assert client.post("/api/chat", json={"question": "What is A*?"}, headers=headers_a).status_code == 200

            blocked = client.post("/api/chat", json={"question": "What is A*?"}, headers=headers_a)
            assert blocked.status_code == 429
            assert int(blocked.headers["retry-after"]) >= 1
            assert "Too many requests" in blocked.json()["detail"]

            # Different client IP B still gets its own independent quota
            headers_b = {"X-Forwarded-For": "203.0.113.11"}
            assert client.post("/api/chat", json={"question": "What is A*?"}, headers=headers_b).status_code == 200
    finally:
        service.close()


def test_rate_limiter_window_expiry_and_disable() -> None:
    """Verify sliding window resets after 60s and max_requests=0 disables rate limiting."""
    now = [100.0]
    limiter = InMemoryRateLimiter(max_requests=2, window_seconds=60.0, clock=lambda: now[0])

    assert limiter.check("1.2.3.4") == (True, 0)
    now[0] = 110.0
    assert limiter.check("1.2.3.4") == (True, 0)
    # At t=120, oldest request (t=100) still has 40s remaining in the 60s window
    now[0] = 120.0
    allowed, retry_after = limiter.check("1.2.3.4")
    assert allowed is False
    assert retry_after == 40

    # Advancing past t=160 expires the oldest request and allows a new one
    now[0] = 160.1
    assert limiter.check("1.2.3.4") == (True, 0)

    # Setting max_requests=0 disables rate limiting entirely
    unlimited = InMemoryRateLimiter(max_requests=0)
    for _ in range(5):
        assert unlimited.check("1.2.3.4") == (True, 0)
