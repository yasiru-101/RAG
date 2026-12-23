"""Thread-safe SQLite store managing documents, FTS5 BM25 search, vector cache, and chat turns."""

from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
import threading

import numpy as np

from rag.models import ChatTurn, ChunkRecord, DocumentInfo, SessionSummary


def sanitize_fts_query(raw_query: str) -> str:
    """
    Convert an arbitrary student query into a safe SQLite FTS5 `MATCH` expression.

    Preserves meaningful AI single-letter tokens ('a' for A*, 'q' for Q-learning),
    strips raw FTS5 syntax characters (*, -, (, ), |, ^), and double-quotes every
    token so FTS5 operators like AND/OR/NOT/NEAR cannot raise OperationalError.
    """
    # Extract alphanumeric/underscore tokens while discarding FTS5 operator punctuation
    tokens = re.findall(r"[A-Za-z0-9_]+", raw_query)
    seen: set[str] = set()
    cleaned: list[str] = []

    for tok in tokens:
        low = tok.lower()
        if low in seen:
            continue
        # Drop stray single-character tokens except 'a' (A* search) and 'q' (Q-learning)
        if len(low) == 1 and low not in {"a", "q"}:
            continue
        seen.add(low)
        # Double quotes escape reserved FTS5 boolean keywords such as AND, OR, NOT, NEAR
        cleaned.append(f'"{tok}"')

    return " OR ".join(cleaned)


class SQLiteRAGStore:
    """Persistent SQLite storage with FTS5 BM25 lexical search and cached NumPy dense search."""

    def __init__(self, db_path: Path) -> None:
        """Open SQLite connection, initialize schema/triggers, and prepare vector cache."""
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # Guard shared connection and RAM vector cache across FastAPI worker threads
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row

        # Track both in-process writes and external SQLite data_version to hot-reload vectors
        self._write_version = 0
        self._cache_token: tuple[int, int] | None = None
        self._cached_ids: list[int] = []
        self._cached_id_to_idx: dict[int, int] = {}
        self._cached_matrix: np.ndarray | None = None

        self._init_schema()

    def _init_schema(self) -> None:
        """Create core tables, FTS5 virtual table, synchronization triggers, and indexes."""
        with self._lock:
            self._conn.executescript(
                """
                -- Enforce foreign-key cascades (ON DELETE CASCADE) on this connection
                PRAGMA foreign_keys = ON;
                -- Enable Write-Ahead Logging so concurrent readers never block ingestion
                PRAGMA journal_mode = WAL;

                -- Master table tracking ingested PDFs and their SHA-256 content fingerprints
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    ingested_at TEXT NOT NULL
                );

                -- Individual lecture chunks storing page spans, heading, text, and float32 bytes
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    page_start INTEGER NOT NULL,
                    page_end INTEGER NOT NULL,
                    heading TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );

                -- External-content FTS5 index with Porter stemming for BM25 keyword ranking
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    heading,
                    content,
                    content='chunks',
                    content_rowid='id',
                    tokenize='porter unicode61'
                );

                -- Keep FTS5 synchronized automatically after chunk inserts
                CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, heading, content)
                    VALUES (new.id, new.heading, new.content);
                END;

                -- Keep FTS5 synchronized automatically after chunk deletes (including cascades)
                CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, heading, content)
                    VALUES ('delete', old.id, old.heading, old.content);
                END;

                -- Keep FTS5 synchronized if chunk headings or contents are ever updated in place
                CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, heading, content)
                    VALUES ('delete', old.id, old.heading, old.content);
                    INSERT INTO chunks_fts(rowid, heading, content)
                    VALUES (new.id, new.heading, new.content);
                END;

                -- Multi-turn chat transcript table keyed by client session UUID
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                -- Speed up bounded history lookups ordered by insertion ID per session
                CREATE INDEX IF NOT EXISTS idx_chat_session ON chat_messages(session_id, id);
                """
            )
            # Re-assert foreign_keys on the active connection and verify it is active
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.commit()

    def __enter__(self) -> "SQLiteRAGStore":
        """Support `with SQLiteRAGStore(...) as store:` usage."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Close the SQLite connection automatically when leaving a context block."""
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        with self._lock:
            self._conn.close()

    def list_document_hashes(self) -> dict[str, str]:
        """Return `{filename: sha256}` for incremental ingestion comparison."""
        with self._lock:
            rows = self._conn.execute("SELECT filename, sha256 FROM documents").fetchall()
            return {row["filename"]: row["sha256"] for row in rows}

    def list_documents(self) -> list[DocumentInfo]:
        """Return summary metadata for all indexed PDFs ordered alphabetically."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, filename, title, page_count, chunk_count, ingested_at "
                "FROM documents ORDER BY filename ASC"
            ).fetchall()
            return [DocumentInfo(**dict(row)) for row in rows]

    def count_chunks(self) -> int:
        """Return total number of indexed chunks across all documents."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
            return int(row["cnt"])

    def delete_document(self, filename: str) -> None:
        """Delete a document and cascade-remove its chunks and FTS5 entries."""
        with self._lock:
            self._conn.execute("DELETE FROM documents WHERE filename = ?", (filename,))
            self._conn.commit()
            self._write_version += 1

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
        """Atomically replace a document's chunks and embeddings inside one transaction."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding rows ({len(embeddings)})."
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._conn:
                # Deleting any prior row cascades cleanly to `chunks` and `chunks_fts`
                self._conn.execute("DELETE FROM documents WHERE filename = ?", (filename,))
                cur = self._conn.execute(
                    "INSERT INTO documents "
                    "(filename, title, sha256, page_count, chunk_count, ingested_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (filename, title, sha256, page_count, len(chunks), now_iso),
                )
                doc_id = int(cur.lastrowid)

                rows_to_insert = [
                    (
                        doc_id,
                        chunk.chunk_index,
                        chunk.page_start,
                        chunk.page_end,
                        chunk.heading,
                        chunk.content,
                        # Store dense vectors as raw little-endian float32 bytes
                        np.asarray(embeddings[idx], dtype=np.float32).tobytes(),
                    )
                    for idx, chunk in enumerate(chunks)
                ]
                self._conn.executemany(
                    "INSERT INTO chunks "
                    "(doc_id, chunk_index, page_start, page_end, heading, content, embedding) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    rows_to_insert,
                )
            self._write_version += 1
            return doc_id

    def _refresh_vector_cache(
        self,
    ) -> tuple[list[int], dict[int, int], np.ndarray | None]:
        """Reload float32 vectors into RAM whenever local or external writes occurred."""
        with self._lock:
            # Combining local _write_version with SQLite PRAGMA data_version detects both
            # in-process updates and external CLI `rag ingest` commits while serving live
            data_version = int(self._conn.execute("PRAGMA data_version").fetchone()[0])
            token = (self._write_version, data_version)
            if token == self._cache_token:
                return self._cached_ids, self._cached_id_to_idx, self._cached_matrix

            rows = self._conn.execute(
                "SELECT id, embedding FROM chunks ORDER BY id ASC"
            ).fetchall()
            if not rows:
                self._cached_ids = []
                self._cached_id_to_idx = {}
                self._cached_matrix = None
            else:
                self._cached_ids = [int(row["id"]) for row in rows]
                self._cached_id_to_idx = {
                    cid: idx for idx, cid in enumerate(self._cached_ids)
                }
                vectors = [
                    np.frombuffer(row["embedding"], dtype=np.float32) for row in rows
                ]
                self._cached_matrix = np.vstack(vectors)

            self._cache_token = token
            return self._cached_ids, self._cached_id_to_idx, self._cached_matrix

    def search_dense(
        self, query_vec: np.ndarray, limit: int = 20
    ) -> list[tuple[int, float]]:
        """Return top `(chunk_id, cosine_score)` pairs via vectorized NumPy dot product."""
        if limit <= 0:
            return []
        chunk_ids, _, matrix = self._refresh_vector_cache()
        if matrix is None or not chunk_ids:
            return []

        qvec = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        scores = matrix @ qvec
        top_k = min(limit, len(chunk_ids))
        # Use argpartition for O(N) candidate selection before sorting only the top_k slice
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        sorted_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(chunk_ids[int(i)], float(scores[int(i)])) for i in sorted_idx]

    def score_chunks_dense(
        self, query_vec: np.ndarray, chunk_ids: list[int]
    ) -> dict[int, float]:
        """Compute exact dense cosine scores for specific chunk IDs (e.g., BM25-only hits)."""
        if not chunk_ids:
            return {}
        _, id_to_idx, matrix = self._refresh_vector_cache()
        if matrix is None:
            return {}

        qvec = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        result: dict[int, float] = {}
        for cid in chunk_ids:
            row_idx = id_to_idx.get(cid)
            if row_idx is not None:
                result[cid] = float(matrix[row_idx] @ qvec)
        return result

    def search_bm25(self, raw_query: str, limit: int = 20) -> list[int]:
        """Return top chunk IDs ranked by SQLite FTS5 BM25 lexical relevance."""
        if limit <= 0:
            return []
        fts_expr = sanitize_fts_query(raw_query)
        if not fts_expr:
            return []

        with self._lock:
            # Bind sanitized expression via `?` parameter rather than interpolating SQL
            # SQLite bm25() returns smaller (more negative) values for better matches -> ASC
            rows = self._conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? "
                "ORDER BY bm25(chunks_fts) ASC LIMIT ?",
                (fts_expr, limit),
            ).fetchall()
            return [int(row["rowid"]) for row in rows]

    def fetch_chunks_by_ids(self, chunk_ids: list[int]) -> dict[int, ChunkRecord]:
        """Hydrate full `ChunkRecord` objects (joined with document metadata) by ID."""
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT c.id, c.doc_id, d.filename, d.title AS doc_title,
                       c.chunk_index, c.page_start, c.page_end, c.heading, c.content
                FROM chunks c
                JOIN documents d ON d.id = c.doc_id
                WHERE c.id IN ({placeholders})
                """,
                chunk_ids,
            ).fetchall()
            return {int(row["id"]): ChunkRecord(**dict(row)) for row in rows}

    def get_history(self, session_id: str, max_turns: int = 6) -> list[ChatTurn]:
        """Return up to the latest `max_turns` user/assistant pairs in chronological order."""
        if max_turns <= 0:
            return []
        limit = max_turns * 2
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content FROM chat_messages "
                "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
            # Reverse the DESC limit slice so conversation flows oldest -> newest
            return [ChatTurn(role=row["role"], content=row["content"]) for row in reversed(rows)]

    def append_turn(self, session_id: str, question: str, answer: str) -> None:
        """Persist one user question and assistant answer atomically for multi-turn memory."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._conn:
                self._conn.executemany(
                    "INSERT INTO chat_messages (session_id, role, content, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    [
                        (session_id, "user", question, now_iso),
                        (session_id, "assistant", answer, now_iso),
                    ],
                )

    def clear_session(self, session_id: str) -> None:
        """Remove all stored conversation turns belonging to `session_id`."""
        with self._lock:
            self._conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
            self._conn.commit()

    def list_sessions(self, limit: int = 30) -> list[SessionSummary]:
        """List saved local chat sessions ordered most-recently-active first."""
        if limit <= 0:
            return []
        with self._lock:
            # Fetch per-session counts, latest timestamp, and earliest user message as title
            rows = self._conn.execute(
                """
                SELECT
                    m.session_id,
                    COUNT(*) AS message_count,
                    MAX(m.created_at) AS updated_at,
                    COALESCE(
                        (
                            SELECT u.content
                            FROM chat_messages u
                            WHERE u.session_id = m.session_id AND u.role = 'user'
                            ORDER BY u.id ASC
                            LIMIT 1
                        ),
                        'Untitled Chat'
                    ) AS raw_title
                FROM chat_messages m
                GROUP BY m.session_id
                ORDER BY MAX(m.id) DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        summaries: list[SessionSummary] = []
        for row in rows:
            # Collapse newlines/whitespace and clamp sidebar titles cleanly to 60 characters
            clean_title = " ".join(str(row["raw_title"]).split()).strip() or "Untitled Chat"
            if len(clean_title) > 60:
                clean_title = f"{clean_title[:57].rstrip()}..."
            summaries.append(
                SessionSummary(
                    session_id=row["session_id"],
                    title=clean_title,
                    message_count=int(row["message_count"]),
                    updated_at=row["updated_at"],
                )
            )
        return summaries

    def get_session_messages(self, session_id: str) -> list[ChatTurn]:
        """Return every persisted message for `session_id` in chronological order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content FROM chat_messages "
                "WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
            return [ChatTurn(role=row["role"], content=row["content"]) for row in rows]
