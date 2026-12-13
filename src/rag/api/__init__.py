"""FastAPI REST API package for the University AI Module RAG Q&A assistant."""

# Re-export the FastAPI app factory for Uvicorn (`rag.api.app:create_app`) and tests
from rag.api.app import create_app

__all__ = ["create_app"]
