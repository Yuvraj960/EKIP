# Docker Deployment & Containerization Guide

> **Engineering Knowledge Intelligence Platform (EKIP)**  
> Production-grade containerization guide for running EKIP via Docker and Docker Compose.

---

## 1. Overview & Architecture

EKIP provides a containerization setup designed for reliability, reproducibility, and minimal host setup. The container packaging eliminates Python environment discrepancies, standardizes native C-extension dependencies (PyMuPDF, ChromaDB SQLite, and Unstructured), and isolates runtime execution behind non-root security boundaries.

```mermaid
flowchart TD
    subgraph DOCKER_HOST["Docker Host Environment"]
        ENV[".env Configuration File"]
        OLLAMA["Local Ollama Service\n(localhost:11434)"]
        
        subgraph VOLUMES["Persistent Storage"]
            DATA_VOL[("Docker Volume: ekip_data\n/app/data/\n├── chroma_db/\n├── uploaded_docs/\n└── chat_history/")]
        end

        subgraph COMPOSE["Docker Compose Network"]
            direction TB
            UI["ekip-ui Container\n(Streamlit Chat UI)\nhttp://localhost:8501"]
            API["ekip-api Container\n(FastAPI REST Backend)\nhttp://localhost:8000"]
        end
    end

    ENV --> UI
    ENV --> API
    UI <--> DATA_VOL
    API <--> DATA_VOL
    UI -->|"host.docker.internal:11434"| OLLAMA
    API -->|"host.docker.internal:11434"| OLLAMA
```

---

## 2. Quickstart with Docker Compose

The simplest way to run EKIP is with **Docker Compose**. Ensure Docker is running on your machine, then execute:

### 2.1 Launch the Streamlit Web Assistant
```bash
# Start the interactive web UI in the foreground:
docker compose up ekip-ui

# Or run in the background (detached mode):
docker compose up -d ekip-ui
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser to access the chat interface.

### 2.2 Launch Both UI and FastAPI REST Backend
```bash
# Launch both services concurrently:
docker compose up -d

# Check running status:
docker compose ps
```
- **Streamlit Assistant**: [http://localhost:8501](http://localhost:8501)
- **FastAPI Documentation & Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)

### 2.3 View Logs & Stop Containers
```bash
# Stream live container logs:
docker compose logs -f

# Stop and gracefully terminate containers:
docker compose down
```

---

## 3. Running with Docker CLI (Standalone)

You can also build and run standalone containers directly using the standard `docker` CLI:

### 3.1 Build the Image
```bash
docker build -t ekip:latest .
```

### 3.2 Run Streamlit Chat Assistant
```bash
docker run -d \
  --name ekip-ui \
  -p 8501:8501 \
  -v ekip_data:/app/data \
  --env-file .env \
  --add-host=host.docker.internal:host-gateway \
  ekip:latest
```

### 3.3 Run FastAPI REST Backend
```bash
docker run -d \
  --name ekip-api \
  -p 8000:8000 \
  -v ekip_data:/app/data \
  --env-file .env \
  --add-host=host.docker.internal:host-gateway \
  ekip:latest api
```

### 3.4 Run Test Suite Inside Container
Verify that all unit tests, linters, and type checkers pass in the identical Debian runtime:
```bash
# Run isolated unit tests:
docker run --rm ekip:latest test

# Run a specific test file:
docker run --rm ekip:latest test tests/unit/test_chat_history.py
```

---

## 4. Persistent Storage & Data Retention

EKIP writes indexes, uploaded documents, and dialogue threads to disk. When running inside Docker, all application data is mapped to the persistent volume named **`ekip_data`**:

| Path in Container | Purpose | Persistence Mechanism |
|:---|:---|:---|
| `/app/data/chroma_db/` | ChromaDB vector sub-databases & manifest catalog | Persisted in `ekip_data` volume |
| `/app/data/uploaded_docs/` | Extracted zip documents, PDFs, and visual crops | Persisted in `ekip_data` volume |
| `/app/data/chat_history/` | SQLite conversations database (`conversations.db`) | Persisted in `ekip_data` volume |

> [!TIP]
> Even if you rebuild or recreate containers (`docker compose down && docker compose up --build`), all your partitioned document sub-databases, visual diagram crops, and chat sessions remain fully preserved!

### How to Inspect or Back Up Data
```bash
# Inspect the Docker volume:
docker volume inspect ekip_data

# Create a tar backup of indexed data:
docker run --rm -v ekip_data:/data -v $(pwd):/backup alpine tar czf /backup/ekip_backup.tar.gz -C /data .
```

---

## 5. Dual-Engine Networking (Hosted vs Local Ollama)

### 5.1 Cloud-Hosted Gemini Mode
If using Google Gemini, simply ensure your API key is provided in your `.env` file:
```ini
INFERENCE_ENGINE=HOSTED
EMBEDDING_ENGINE=HOSTED
GEMINI_API_KEY=AIzaSy...
```
The container accesses the Google AI APIs over outgoing HTTPS.

### 5.2 Local Ollama Running on Host Machine
When Ollama runs locally on your host machine (outside Docker at `http://localhost:11434`), containers cannot access it via `localhost` (which refers to the container itself).

EKIP's `compose.yaml` automatically configures:
```yaml
extra_hosts:
  - "host.docker.internal:host-gateway"
environment:
  - OLLAMA_OR_ANY_LOCAL_ENDPOINT=http://host.docker.internal:11434
```
This enables containerized EKIP to reach Ollama models (e.g. `llama3.2:3b`, `nomic-embed-text`, and `qwen2.5-vl:3b`) running natively on your GPU with zero configuration!

---

## 6. Container Security & Production Best Practices

- **Non-Root Execution**: Runs as user `ekip` (UID 1000). The container has no root filesystem write access outside its designated `/app/data` workspace.
- **Fast Deterministic Builds with `uv`**: Uses `uv.lock` with dependency caching (`--mount=type=cache,target=/root/.cache/uv`), reducing rebuild times to seconds.
- **Automated Healthchecks**: Built-in health probing via `curl` checking `/health` (API) and `/_stcore/health` (Streamlit) every 15 seconds.
- **Minimal Footprint**: Multi-stage Debian slim base (`python:3.12-slim-bookworm`) eliminates unnecessary package bloat and keeps the build context small.
