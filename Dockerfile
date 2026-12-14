# Dockerfile — Production container image for AWS App Runner (Python 3.14 + uv + FastEmbed + SQLite)

# Use official Astral uv image pre-bundled with Python 3.14 on Debian Bookworm Slim
FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim

# Compile Python bytecode for faster container startup and copy files cleanly across layers
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    FASTEMBED_CACHE_DIR=/app/.fastembed_cache \
    WARM_UP_EMBEDDER_ON_STARTUP=true \
    PORT=8000

WORKDIR /app

# Install only production runtime dependencies first to leverage Docker layer caching
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

# Bake BAAI/bge-small-en-v1.5 ONNX weights into the image so runtime startup needs no network download
RUN /app/.venv/bin/python -c "\
from rag.config import get_settings; \
from rag.retrieval import FastEmbedder; \
s = get_settings(); \
FastEmbedder(s.embedding_model, cache_dir=s.fastembed_cache_dir).warm_up()"

# Copy lecture PDFs and pre-build data/rag.db during image build for instant cold-start readiness
COPY data/pdfs ./data/pdfs
RUN /app/.venv/bin/rag ingest

# Drop root privileges before running the public FastAPI server
RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Honor App Runner's PORT variable and proxy headers (X-Forwarded-For) for per-IP rate limiting
CMD ["sh", "-c", "/app/.venv/bin/uvicorn rag.api.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips '*'"]
