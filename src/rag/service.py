"""Shared application orchestrator powering both the CLI and FastAPI endpoints."""

import uuid

import anthropic

from rag.config import Settings
from rag.generation import CitationAnswerer, QueryRewriter
from rag.ingestion import ingest_directory
from rag.models import AnswerResponse, ChatTurn, DocumentInfo, IngestSummary, SessionSummary
from rag.retrieval import Embedder, FastEmbedder, HybridRetriever, SQLiteRAGStore


class RAGService:
    """Coordinates storage, multi-turn history, query rewriting, retrieval, and citation answers."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: SQLiteRAGStore,
        embedder: Embedder,
        rewriter: QueryRewriter | None = None,
        answerer: CitationAnswerer | None = None,
    ) -> None:
        """Bind configuration, persistence, embedding, and optional pre-built LLM helpers."""
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.retriever = HybridRetriever(store=store, embedder=embedder, settings=settings)
        # Keep Claude clients lazy so `rag ingest` and `rag status` work without an API key
        self._rewriter = rewriter
        self._answerer = answerer

    @classmethod
    def from_settings(cls, settings: Settings) -> "RAGService":
        """Build a production RAGService backed by SQLiteRAGStore and FastEmbedder."""
        store = SQLiteRAGStore(settings.db_path)
        embedder = FastEmbedder(
            settings.embedding_model,
            cache_dir=settings.fastembed_cache_dir,
        )
        return cls(settings=settings, store=store, embedder=embedder)

    def warm_up(self) -> None:
        """Pre-load embedding weights when supported so the first user query has zero cold start."""
        warm_fn = getattr(self.embedder, "warm_up", None)
        if callable(warm_fn):
            warm_fn()

    def __enter__(self) -> "RAGService":
        """Support `with RAGService.from_settings(...) as svc:` lifecycle management."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Close the SQLite store cleanly when exiting a context manager."""
        self.close()

    def close(self) -> None:
        """Close underlying storage resources."""
        self.store.close()

    def _ensure_generators(self) -> tuple[QueryRewriter, CitationAnswerer]:
        """Validate `ANTHROPIC_API_KEY` and lazily instantiate Claude rewrite/answer clients."""
        if self._rewriter is None or self._answerer is None:
            api_key = self.settings.require_api_key()
            client = anthropic.Anthropic(api_key=api_key)
            self._rewriter = QueryRewriter(client=client, settings=self.settings)
            self._answerer = CitationAnswerer(client=client, settings=self.settings)
        return self._rewriter, self._answerer

    def ingest(self, *, force: bool = False) -> IngestSummary:
        """Run incremental SHA-256 PDF folder synchronization on `settings.pdf_dir`."""
        return ingest_directory(
            self.settings.pdf_dir,
            self.store,
            self.embedder,
            self.settings,
            force=force,
        )

    def list_documents(self) -> list[DocumentInfo]:
        """Return metadata for all indexed PDFs ordered alphabetically."""
        return self.store.list_documents()

    def count_chunks(self) -> int:
        """Return total number of indexed chunks in the store."""
        return self.store.count_chunks()

    def clear_session(self, session_id: str) -> None:
        """Erase persisted multi-turn history for `session_id`."""
        self.store.clear_session(session_id)

    def list_sessions(self, limit: int = 30) -> list[SessionSummary]:
        """Return saved local chat sessions ordered newest-first for the UI sidebar."""
        return self.store.list_sessions(limit=limit)

    def get_session_messages(self, session_id: str) -> list[ChatTurn]:
        """Return the full chronological message history for one saved session."""
        return self.store.get_session_messages(session_id)

    def answer(self, question: str, session_id: str | None = None) -> AnswerResponse:
        """
        Answer a student question with multi-turn context and verified PDF citations.

        Persists the user/assistant turn only after generation completes cleanly so failed
        API calls do not corrupt conversation history.
        """
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Question cannot be empty.")

        # Reuse trimmed client session ID or mint a new UUID for fresh conversations
        active_session = session_id.strip() if session_id and session_id.strip() else str(uuid.uuid4())
        rewriter, answerer = self._ensure_generators()

        # 1. Load bounded conversation history (last N user/assistant pairs)
        history = self.store.get_history(
            active_session, max_turns=self.settings.max_history_turns
        )

        # 2. Rewrite follow-up questions into standalone search queries (skipped on Turn 1)
        search_query, rewritten_query = rewriter.rewrite(clean_question, history)

        # 3. Retrieve top-K hybrid (dense + FTS5 BM25) candidates
        candidates = self.retriever.retrieve(search_query, top_k=self.settings.top_k)

        # 4. Generate citation-grounded answer or explicit general-AI fallback
        answer_text, grounding, citations, considered = answerer.generate(
            question=clean_question,
            history=history,
            candidates=candidates,
        )

        # 5. Persist conversation turn atomically after successful generation
        self.store.append_turn(active_session, clean_question, answer_text)

        return AnswerResponse(
            session_id=active_session,
            answer=answer_text,
            grounding=grounding,
            rewritten_query=rewritten_query,
            citations=citations,
            sources_considered=considered,
        )
