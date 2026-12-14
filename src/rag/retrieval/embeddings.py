"""Local embedding abstraction and lazy-loaded FastEmbed ONNX CPU wrapper."""

from pathlib import Path
from typing import Protocol

import numpy as np

# Official retrieval instruction recommended for BAAI/bge-*-en-v1.5 search queries
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    """Interface shared by FastEmbedder in production and deterministic fakes in tests."""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return an L2-normalized float32 matrix of shape (len(texts), dim)."""
        ...

    def embed_query(self, query: str) -> np.ndarray:
        """Return an L2-normalized float32 vector of shape (dim,)."""
        ...


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row vector to unit L2 norm so cosine similarity equals dot product."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    # Substitute 1.0 for any zero-norm vector to avoid division-by-zero producing NaNs
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / safe_norms).astype(np.float32)


class FastEmbedder:
    """Lazy-loading local ONNX embedder backed by `fastembed.TextEmbedding`."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str | Path | None = None,
    ) -> None:
        """Store model identifier and optional cache path while deferring ONNX load."""
        self.model_name = model_name
        # Convert Path to string when provided so fastembed receives a standard str path
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        # Defer loading ONNX weights so offline tests or status checks avoid startup overhead
        self._model = None

    def _get_model(self):
        """Import and instantiate `fastembed.TextEmbedding` lazily on first use."""
        if self._model is None:
            from fastembed import TextEmbedding

            # Omit cache_dir when None to preserve compatibility with single-arg test doubles
            if self.cache_dir is not None:
                self._model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=self.cache_dir,
                )
            else:
                self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def warm_up(self) -> None:
        """Eagerly load ONNX weights into memory (used at Docker build and API startup)."""
        self._get_model()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Batch-embed document chunks into an L2-normalized float32 matrix."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        # Materialize generator output into a contiguous float32 array before normalizing
        matrix = np.asarray(list(model.embed(texts)), dtype=np.float32)
        if matrix.ndim == 1:
            # Ensure 2D (1, dim) shape even if a mocked backend yields a flat single vector
            matrix = matrix.reshape(1, -1)
        return _l2_normalize(matrix)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed one search query, applying BGE's retrieval prefix for BGE models."""
        # BGE models use an instruction prefix solely on queries (never on document chunks)
        text = f"{_BGE_QUERY_PREFIX}{query}" if "bge-" in self.model_name.lower() else query
        model = self._get_model()
        vec = np.asarray(list(model.embed([text])), dtype=np.float32)
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)
        return _l2_normalize(vec)[0]
