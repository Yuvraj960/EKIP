# ==============================================================================
# Dockerfile — Production container image for EKIP
# ==============================================================================

FROM python:3.12-slim-bookworm AS base

# Install uv binary from official distribution
COPY --from=ghcr.io/astral-sh/uv:0.6.2 /uv /uvx /bin/

# Environment configuration
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    API_HOST=0.0.0.0 \
    API_PORT=8000

# Install required system packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency specifications for cached package installation
COPY pyproject.toml uv.lock ./

# Install project dependencies into virtual environment
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Copy source code and application assets
COPY app/ app/
COPY mcp_server/ mcp_server/
COPY scripts/ scripts/
COPY tests/ tests/
COPY data/sample_docs/ data/sample_docs/
COPY streamlit_app.py .env.example README.md docker-entrypoint.sh ./

# Sync project installation
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# Prepare data directories and permissions
RUN chmod +x /app/docker-entrypoint.sh \
    && mkdir -p /app/data/chroma_db /app/data/uploaded_docs /app/data/chat_history /app/data/models/reranker

# Setup non-root user for security
RUN useradd -m -u 1000 -s /bin/bash ekip \
    && chown -R ekip:ekip /app

USER ekip

# Expose Streamlit (8501) and FastAPI (8000)
EXPOSE 8501 8000

# Health check probing either Streamlit or FastAPI
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || curl -f http://localhost:8000/health || exit 1

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["start"]
