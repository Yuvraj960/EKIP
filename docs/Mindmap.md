# EKIP Full Project Mindmap

## 1. Project Identity

```
EKIP — Engineering Knowledge Intelligence Platform
├── What it does
│   ├── Answers developer questions from indexed engineering documents
│   ├── Always cites source passages in its answers
│   ├── Admits when evidence is insufficient (no hallucination)
│   └── Runs small bounded actions (search, draft checklist) with approval
│
├── Who uses it
│   ├── Administrator: adds and manages documents
│   └── Developer/User: asks questions, reviews answers and citations
│
└── Design principles
    ├── RAG is the default — agent only for explicit action requests
    ├── All model outputs validated with Pydantic before returning
    ├── Tool calls require explicit permission (allowlist enforced in code)
    ├── Build phase-by-phase — verify before moving forward
    └── Simple over clever — every file has one clear purpose
```

---

## 2. Tech Stack

```
Tech Stack
├── Language: Python 3.11+
├── Package manager: uv (fallback: pip)
│
├── AI / LLM & Embeddings (Dual Engine)
│   ├── Hosted Engine: Google Gemini (gemini-3.1-flash-lite, models/gemini-embedding-001)
│   ├── Local Engine: Ollama / Local Endpoint (llama3.2:3b, nomic-embed-text for 4GB VRAM)
│   ├── Orchestration: LangChain + LCEL (Runnables)
│   └── Tracing + Eval: LangSmith
│
├── Storage
│   ├── Vector store: ChromaDB (local, disk-persisted)
│   └── Document corpus: local filesystem (data/sample_docs/)
│
├── API + UI
│   ├── REST API: FastAPI + Uvicorn
│   └── Chat UI: Streamlit
│
├── Deployment & Containerization
│   ├── Container engine: Docker (python:3.12-slim-bookworm + astral-sh/uv)
│   ├── Orchestration: Docker Compose (ekip-ui, ekip-api services)
│   ├── Networking: host.docker.internal:host-gateway (Host Ollama access)
│   └── Persistence: Named volume ekip_data -> /app/data
│
├── Agent + Tools
│   ├── Agent framework: LangChain agent
│   ├── Tool protocol: MCP (Model Context Protocol)
│   └── Tool allowlist: enforced in app/core/permissions.py
│
└── Testing + Quality
    ├── Tests: pytest + pytest-asyncio
    ├── Linter/formatter: ruff
    └── Type checker: mypy
```

---

## 3. Repository Layout

```
ekip/ (project root)
│
├── app/                        [Main application package]
│   ├── __init__.py
│   ├── api/                    [FastAPI: routes, request/response schemas]
│   │   ├── __init__.py
│   │   ├── routes.py           - API endpoint definitions
│   │   └── schemas.py          - Pydantic models for API I/O
│   │
│   ├── core/                   [Infrastructure: config, logging, errors, permissions, llm, tracing]
│   │   ├── __init__.py
│   │   ├── config.py           - Settings loaded from .env via pydantic-settings
│   │   ├── llm.py              - Centralized LLM factory
│   │   ├── tracing.py          - Centralized LangSmith custom tracing & helpers
│   │   ├── logging.py          - Structured logging setup
│   │   ├── errors.py           - Custom exception classes
│   │   └── permissions.py      - Tool allowlist and permission checks
│   │
│   ├── ingestion/              [Document processing pipeline]
│   │   ├── __init__.py
│   │   ├── loaders.py          - Multi-format document loaders (.md, .pdf, .docx, .csv, .tsv, .html, .txt, .json, .yaml, .rst)
│   │   ├── chunker.py          - Document-aware & hybrid semantic splitter
│   │   ├── semantic_chunker.py - Sentence-window cosine-distance breakpoint splitter
│   │   ├── indexer.py          - Dual ChromaDB vector + BM25 lexical indexer
│   │   ├── run_ingest.py       - CLI entry point for folder ingestion
│   │   └── zip_handler.py      - Safe zip archive extraction & auto-ingestion
│   │
│   ├── multimodal/             [Multimodal RAG visual subsystem]
│   │   ├── __init__.py
│   │   ├── models.py           - ElementType enum and ExtractedVisualElement model
│   │   ├── extractor.py        - PyMuPDF vector/raster extractor & format dispatchers
│   │   ├── describer.py        - VLM descriptor (Gemini / Qwen-VL) with disk caching
│   │   └── pipeline.py         - End-to-end visual scanner & LangChain chunk generator
│   │
│   ├── history/                [Conversational memory & session persistence]
│   │   ├── __init__.py
│   │   ├── models.py           - ChatMessageRecord and ChatSessionRecord models
│   │   └── storage.py          - SQLite conversations database repository (data/chat_history/)
│   │
│   ├── retrieval/              [Production 3-stage retrieval]
│   │   ├── __init__.py
│   │   ├── bm25_store.py       - Per-archive JSON BM25Okapi store with Lucene IDF
│   │   ├── hybrid.py           - Weighted Reciprocal Rank Fusion (RRF) engine
│   │   ├── reranker.py         - ONNX FlashRank & optional CrossEncoder reranker
│   │   ├── retriever.py        - 3-stage Vector + BM25 -> RRF -> Rerank orchestrator
│   │   └── context.py          - Format chunks into context string with provenance citations
│   │
│   ├── chains/                 [LCEL pipelines]
│   │   ├── __init__.py
│   │   ├── classify.py         - Classify query as KNOWLEDGE or ACTION
│   │   └── answer.py           - RAG answer chain: retrieve → format → generate → validate
│   │
│   ├── agents/                 [Bounded agent]
│   │   ├── __init__.py
│   │   ├── agent.py            - Agent loop with allowlist enforcement
│   │   └── tools.py            - Tool implementations (search, draft checklist)
│   │
│   ├── mcp/                    [MCP client]
│   │   ├── __init__.py
│   │   └── client.py           - Connect to MCP server, discover tools, adapt for agent
│   │
│   ├── services/               [Orchestration — ties everything together]
│   │   ├── __init__.py
│   │   └── orchestrator.py     - Route requests: classifier → RAG or Agent
│   │
│   ├── cli.py                  - Unified CLI dispatcher (ekip start, api, ingest)
│   └── __init__.py
│
├── mcp_server/                 [Standalone MCP server]
│   ├── __init__.py
│   └── server.py               - Exposes knowledge search as an MCP tool
│
├── data/
│   ├── sample_docs/            - Demo corpus: .md/.pdf engineering docs
│   └── evals/                  - Evaluation Q&A pairs
│       └── eval_set.json       - {question, expected_answer, source}
│
├── tests/
│   ├── unit/                   - Fast isolated tests (mock LLM/DB)
│   │   ├── __init__.py
│   │   ├── test_chunker.py
│   │   ├── test_loaders.py
│   │   ├── test_classify.py
│   │   ├── test_permissions.py
│   │   └── test_schemas.py
│   └── integration/            - Tests with real components (use sparingly)
│       └── __init__.py
│
├── docs/
│   ├── mindmap.md            
│   ├── architecture.md        - Architecture diagrams
│   ├── docker_guide.md         - Docker deployment & Compose orchestration guide
│   ├── multimodal_rag_guide.md - Multimodal RAG architecture & setup
│   └── local_engine_guide.md   - Local Ollama setup guide
│
├── .agents/                    - AI session context and prompt templates
│   ├── README.md
│   ├── context.md              - Paste at start of new AI session
│   ├── phase_tracker.md        - Current phase status
│   └── prompts/                - Ready-to-use prompt templates
│       ├── ingest_helper.md
│       ├── rag_helper.md
│       └── debug_helper.md
│
├── GEMINI.md                   - Rules for AI assistance on this project
├── streamlit_app.py            - Streamlit chat UI with zip upload & ingestion
├── ekip.bat                    - Windows CMD custom launcher (ekip start)
├── ekip.ps1                    - Windows PowerShell custom launcher
├── ekip                        - Unix/Git Bash custom launcher
├── Dockerfile                  - Production multi-stage Docker container
├── compose.yaml                - Docker Compose orchestration (ekip-ui, ekip-api)
├── docker-entrypoint.sh        - POSIX container startup and directory manager
├── .dockerignore               - Container build context exclusion rules
├── .env.example                - Environment variable template
├── .gitignore
├── pyproject.toml              - Dependencies, console scripts, tool config
└── README.md                   - Project overview and quick start
```

---

## 4. Data Flow — How a Query Travels Through the System

```
User question (Streamlit UI)
        │
        ▼
FastAPI route (app/api/routes.py)
        │
        ▼
Orchestrator (app/services/orchestrator.py)
        │
        ▼
Request Classifier (app/chains/classify.py)
        │
   ┌────┴────┐
   │         │
KNOWLEDGE  ACTION
   │         │
   ▼         ▼
RAG Chain  Bounded Agent (app/agents/agent.py)
(answer.py)   │
   │      ┌───┴───┐
   │      │       │
   │   Search   Draft
   │   Tool     Tool
   │      │       │
   │      └───┬───┘
   │          │
   │      (Phase 6: via MCP server)
   │
   ▼
Pydantic validation (AnswerResponse)
        │
        ▼
API response with answer + citations
        │
        ▼
LangSmith trace (every step)
```

---

## 5. Key Invariants

```
Invariants
├── RAG is the default path — agent only for classified ACTION_REQUEST
├── All LLM outputs validated with Pydantic before API return
├── Agent tools checked against allowlist in app/core/permissions.py
├── No raw API keys in source code — all from .env
├── No writes to external systems without explicit user approval
└── Chunk metadata must always include: source, title, section, chunk_id
```

---

## 6. Environment Variables Reference

| Variable | Used in | Purpose |
|----------|---------|---------|
| `GOOGLE_API_KEY` | `app/core/config.py` | Gemini LLM and embedding access |
| `CHAT_MODEL` | `app/chains/` | Which Gemini model for chat |
| `EMBED_MODEL` | `app/ingestion/indexer.py` | Which model for embeddings |
| `LANGSMITH_API_KEY` | Auto-read by LangSmith | Tracing and evaluation |
| `LANGSMITH_PROJECT` | Auto-read by LangSmith | Project grouping in LangSmith UI |
| `CHROMA_PERSIST_DIR` | `app/ingestion/indexer.py` | Where ChromaDB saves data |
| `CHROMA_COLLECTION_NAME` | `app/ingestion/indexer.py` | ChromaDB collection name |
| `RETRIEVAL_TOP_K` | `app/retrieval/retriever.py` | Number of chunks to retrieve |
| `RETRIEVAL_MIN_SCORE` | `app/retrieval/retriever.py` | Min similarity threshold |
| `CHUNK_SIZE` | `app/ingestion/chunker.py` | Characters per chunk |
| `CHUNK_OVERLAP` | `app/ingestion/chunker.py` | Overlap between chunks |
| `API_HOST` | `app/api/routes.py` | FastAPI server host |
| `API_PORT` | `app/api/routes.py` | FastAPI server port |
| `LOG_LEVEL` | `app/core/logging.py` | Logging verbosity |
