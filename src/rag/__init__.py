"""University AI Module RAG Q&A package exporting the CLI `main` entrypoint."""

# Re-export the CLI entrypoint required by `[project.scripts] rag = "rag:main"` in pyproject.toml
from rag.cli import main

__version__ = "0.1.0"
__all__ = ["__version__", "main"]
