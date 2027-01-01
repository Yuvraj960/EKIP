#!/bin/sh
set -e

# ==============================================================================
# docker-entrypoint.sh — Container entrypoint dispatcher for EKIP
# ==============================================================================

# Ensure data persistence directories exist with proper permissions
mkdir -p /app/data/chroma_db
mkdir -p /app/data/uploaded_docs
mkdir -p /app/data/chat_history
mkdir -p /app/data/models/reranker

# If .env does not exist, initialize from template
if [ ! -f /app/.env ] && [ -f /app/.env.example ]; then
    cp /app/.env.example /app/.env
    echo "[EKIP Docker] Initialized default .env from .env.example"
fi

# Dispatch based on first argument
case "$1" in
    start|streamlit|"")
        echo "[EKIP Docker] Launching Streamlit Web Assistant on http://0.0.0.0:8501..."
        exec uv run streamlit run streamlit_app.py \
            --server.port=8501 \
            --server.address=0.0.0.0 \
            --server.headless=true
        ;;
    api|fastapi)
        echo "[EKIP Docker] Launching FastAPI REST Backend on http://0.0.0.0:8000..."
        exec uv run uvicorn app.api.routes:app \
            --host 0.0.0.0 \
            --port 8000
        ;;
    test)
        shift
        echo "[EKIP Docker] Running EKIP test suite..."
        exec uv run pytest tests/unit/ "$@"
        ;;
    mcp)
        echo "[EKIP Docker] Launching Standalone MCP Server..."
        exec uv run python -m mcp_server.server
        ;;
    *)
        exec "$@"
        ;;
esac
