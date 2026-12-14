"""FastAPI REST backend with CORS support, lifespan management, and chat UI serving."""

from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from rag.api.rate_limit import InMemoryRateLimiter, extract_client_ip
from rag.config import Settings, get_settings
from rag.models import AnswerResponse, DocumentInfo
from rag.service import RAGService

# Path to the built-in zero-build single-page chat UI served at GET /
_STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


class ChatRequest(BaseModel):
    """Incoming JSON request payload for `POST /api/chat`."""

    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


def create_app(
    *,
    service: RAGService | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """
    Build and configure the FastAPI application.

    Accepts an optional pre-built `RAGService` so tests can inject offline fakes
    without touching `.env` or `data/rag.db`.
    """
    active_settings = settings or (service.settings if service else get_settings())
    # Only close the SQLite store on shutdown when this app owns its lifecycle
    owns_service = service is None
    app_service = service

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Initialize shared RAGService on startup and close SQLite on shutdown."""
        nonlocal app_service
        if app_service is None:
            app_service = RAGService.from_settings(active_settings)
        # Pre-load ONNX embedding weights during container boot so health probes stay truthful
        if active_settings.warm_up_embedder_on_startup:
            app_service.warm_up()
        app.state.rag = app_service
        try:
            yield
        finally:
            if owns_service and app_service is not None:
                app_service.close()

    # Guard /api/chat against abuse and protect Anthropic credits with per-IP rate limiting
    rate_limiter = InMemoryRateLimiter(
        max_requests=active_settings.rate_limit_per_minute,
        window_seconds=60.0,
    )

    app = FastAPI(
        title="University AI Module RAG API",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Browser Fetch/CORS forbids allow_credentials=True when allow_origins contains "*"
    allow_credentials = active_settings.cors_origins != ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        """Serve the built-in single-page chat UI."""
        if not _STATIC_INDEX.exists():
            raise HTTPException(status_code=404, detail="Chat UI index.html not found.")
        return HTMLResponse(_STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict:
        """Report indexed document/chunk counts and API key configuration status."""
        svc: RAGService = app.state.rag
        docs = svc.list_documents()
        return {
            "status": "ok",
            "documents": len(docs),
            "chunks": svc.count_chunks(),
            "api_key_configured": bool(svc.settings.anthropic_api_key.strip()),
        }

    @app.get("/api/documents", response_model=list[DocumentInfo])
    def list_documents() -> list[DocumentInfo]:
        """List metadata for all currently indexed lecture PDFs."""
        svc: RAGService = app.state.rag
        return svc.list_documents()

    @app.post("/api/chat", response_model=AnswerResponse)
    def chat(payload: ChatRequest, request: Request) -> AnswerResponse:
        """Answer a student question with multi-turn memory and verified PDF citations."""
        allowed, retry_after = rate_limiter.check(extract_client_ip(request))
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Too many requests. Please wait {retry_after} seconds "
                    "before asking another question."
                ),
                headers={"Retry-After": str(retry_after)},
            )

        svc: RAGService = app.state.rag
        try:
            return svc.answer(payload.question, session_id=payload.session_id)
        except ValueError as exc:
            # Map validation errors (blank question or missing API key) to HTTP 400
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except anthropic.APIStatusError as exc:
            # Forward HTTP status and readable message from Anthropic instead of an opaque 500
            msg = getattr(exc, "message", str(exc))
            raise HTTPException(
                status_code=exc.status_code,
                detail=f"Anthropic API error ({exc.status_code}): {msg}",
            ) from exc
        except anthropic.APIError as exc:
            # Surface connection, timeout, or SDK-level Anthropic errors cleanly as HTTP 502
            raise HTTPException(status_code=502, detail=f"Anthropic API error: {exc}") from exc

    @app.delete("/api/sessions/{session_id}")
    def reset_session(session_id: str) -> dict:
        """Clear saved multi-turn history for a chat session."""
        svc: RAGService = app.state.rag
        svc.clear_session(session_id)
        return {"status": "cleared", "session_id": session_id}

    return app
