# Production RAG Engineering Guide

> **Core Modules**: `app/ingestion/chunker.py`, `app/ingestion/semantic_chunker.py`, `app/retrieval/bm25_store.py`, `app/retrieval/hybrid.py`, `app/retrieval/reranker.py`, `app/retrieval/retriever.py`

EKIP implements a **3-pillar Production RAG architecture** that pairs format-aware semantic chunking, scale-invariant Hybrid Search (BM25 + Dense Vector with Weighted Reciprocal Rank Fusion), and a lightweight CPU ONNX Cross-Encoder Reranker—all seamlessly integrated with multi-archive sub-database partitioning, multimodal visual citations, and fail-fast stage diagnostics.

---

## 1. End-to-End Architecture

```mermaid
flowchart TD
    A["Engineering Docs (.zip / Folder)"] --> B["Format-Aware Structural Splitter<br/>(Markdown, JSON, YAML, HTML, PDF, DOCX)"]
    B --> C{"Section > CHUNK_SIZE?"}
    C -- "Yes (HYBRID/SEMANTIC)" --> D["Semantic Breakpoint Refinement<br/>(Batched Sentence Cosine Distance)"]
    C -- "No" --> E["Enriched Chunks + Breadcrumb Metadata"]
    D --> E
    E --> F1[("ChromaDB Sub-DB<br/>data/chroma_db/&lt;slug&gt;/chroma.sqlite3")]
    E --> F2[("Safe JSON BM25 Store<br/>data/chroma_db/&lt;slug&gt;/bm25_index.json")]

    Q["User Query"] --> R1["Stage 1a: Dense Vector Search<br/>(ChromaDB Top-20)"]
    Q --> R2["Stage 1b: Engineering-Aware BM25<br/>(Lucene IDF Top-20)"]
    R1 --> R3["Stage 1c: Weighted RRF Fusion<br/>w_vec=0.6, w_bm25=0.4, k=60"]
    R2 --> R3
    R3 --> R4["Stage 2: ONNX Cross-Encoder Reranker<br/>(FlashRank ms-marco-MiniLM-L-12-v2)"]
    R4 --> R5{"rerank_score >= 0.15?"}
    R5 -- "No" --> INS["Fast Reject: INSUFFICIENT EVIDENCE"]
    R5 -- "Yes" --> OUT["Top-K Grounded Answer + Citations + Provenance"]
```

---

## 2. Pillar 1 — Semantic & Document-Aware Chunking

Standard fixed-character splitters break Markdown tables mid-row, slice fenced code blocks mid-function, and lose parent heading context. EKIP's chunker (`app/ingestion/chunker.py` + `app/ingestion/semantic_chunker.py`) operates in two stages:

### Stage 1: Format-Aware Structural Splitting
- **Markdown / RST**: Parses heading hierarchies (`#`–`####`) while **ignoring `#` comments inside fenced code blocks**, producing full breadcrumbs (e.g., `Deployment Guide > Rollback Procedure`). Empty title-only preludes are merged cleanly into their first substantive section.
- **Atomic Block Protection**: Fenced code blocks (` ``` ` / `~~~`) and contiguous Markdown tables (`| ... |`) are treated as indivisible units and tagged with `has_code_block` / `has_table` metadata.
- **JSON & YAML**: Splits along logical JSON object boundaries (`RecursiveJsonSplitter`) and top-level YAML keys (`database:`, `cache:`).
- **PDF / DOCX / TXT**: Detects numbered engineering headings (`1.2 Authentication Flow`, `Section 3: Rollback`) and paragraph boundaries.
- **Contextual Header Prepending**: Optionally prepends `[Title | Section Hierarchy]` to non-heading chunks (`PREPEND_SECTION_CONTEXT=true`) so both dense vectors and BM25 match section titles even for deep chunks.

### Stage 2: Semantic Breakpoint Refinement
- When `CHUNKING_STRATEGY=HYBRID` (default) or `SEMANTIC`, any **oversized prose section** exceeding `CHUNK_SIZE` is split into sentences (preserving versions like `v2.4.1`, IPs like `127.0.0.1`, and abbreviations like `e.g.`), grouped into sliding windows, embedded in **one batched call**, and split where adjacent cosine distance exceeds `SEMANTIC_BREAKPOINT_PERCENTILE` (default `90.0`).
- **Fail-Fast Graceful Fallback**: If embeddings are unavailable (rate limit, missing key, offline), EKIP logs a single `[Stage: Semantic Chunking]` warning with remediation guidance and immediately falls back to structural splitting—zero blind retries.

### Chunking Strategy Modes (`CHUNKING_STRATEGY`)
| Mode | Behavior | Extra Embedding Calls | Best For |
|---|---|---|---|
| **`HYBRID`** *(default)* | Structural splitting first; semantic refinement only on oversized prose sections | Minimal (only long unstructured sections) | Production engineering docs |
| **`DOCUMENT_AWARE`** | Pure structural splitting with atomic code/table protection | **0** | Free-tier API quota conservation |
| **`SEMANTIC`** | Semantic breakpoint splitting across oversized sections | Moderate | Long unstructured prose / PDFs |
| **`RECURSIVE`** | Legacy `RecursiveCharacterTextSplitter` | **0** | Backward-compatibility benchmarking |

---

## 3. Pillar 2 — Hybrid Search (BM25 + Dense Vector + RRF)

### Why Hybrid Search?
- **Dense Vector Search (ChromaDB)** captures conceptual paraphrases (*"recover from bad release"* ↔ *"rollback procedure"*), but smooths out exact engineering tokens.
- **BM25 Lexical Search (`app/retrieval/bm25_store.py`)** excels at exact error codes (`ERR_503_UPSTREAM_TIMEOUT`), env vars (`JWT_EXPIRY_SEC`), endpoints (`/api/v1/ask`), and version strings (`v2.4.1`).

### Engineering-Aware Tokenization & Lucene Positive IDF
- `tokenize_engineering_text()` emits **both** the exact identifier (`err_503_timeout`, `getaccesstoken`, `v2.4.1`) and split sub-tokens (`err`, `503`, `timeout`, `get`, `access`, `token`).
- Applies **Lucene Positive IDF smoothing**:
  $$\text{IDF}(t) = \ln\!\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$$
  ensuring exact matches score strictly positive even on small 1–2 chunk archives where classical Okapi IDF collapses to zero.

### Partitioned JSON Storage & Auto-Backfill
- Persisted as plain UTF-8 JSON (zero `pickle`) at `data/chroma_db/<archive_slug>/bm25_index.json` alongside `chroma.sqlite3`.
- Automatically wiped on `ekip reset` or single-archive deletion, and persisted automatically inside the Docker `ekip_data` volume.
- **Zero-Migration Backfill**: If an older archive has `chroma.sqlite3` without `bm25_index.json`, EKIP lazily reconstructs the BM25 index from ChromaDB on first query.

### Weighted Reciprocal Rank Fusion (`app/retrieval/hybrid.py`)
$$\text{RRF}(d) = w_{\text{vec}} \cdot \frac{1}{k + r_{\text{vec}}(d)} + w_{\text{bm25}} \cdot \frac{1}{k + r_{\text{bm25}}(d)}$$
- Defaults: `HYBRID_VECTOR_WEIGHT=0.6`, `HYBRID_BM25_WEIGHT=0.4`, `HYBRID_RRF_K=60`.
- Deduplicates by `(archive_name, source, chunk_id)` while preserving all multimodal visual metadata (`image_path`, `page_number`, `element_type`).

---

## 4. Pillar 3 — Cross-Encoder Reranking

Bi-encoders encode queries and passages independently. A **Cross-Encoder** (`app/retrieval/reranker.py`) scores `(query, passage)` jointly through full cross-attention, elevating the exact answer to Rank #1 and scoring off-topic queries (e.g., *"mattar paneer recipe"*) near `0.00`.

### Runtime Options & Hardware Matrix

| Backend (`RERANKER_BACKEND`) | Model (`RERANKER_MODEL`) | Model Size | VRAM Used | CPU Latency (20 chunks) | Recommended Hardware |
|---|---|---|---|---|---|
| **`FLASHRANK`** *(default)* | `ms-marco-MiniLM-L-12-v2` | ~22–34 MB ONNX | **0 MB** | ~40–120 ms | Hosted Cloud, RTX 4050 6GB (leaves 100% VRAM for Ollama), Docker |
| **`FLASHRANK`** *(ultra-light)* | `ms-marco-TinyBERT-L-2-v2` | ~4 MB ONNX | **0 MB** | ~10–25 ms | Low-RAM / weak CPU laptops |
| **`CROSS_ENCODER`** *(opt-in)* | `BAAI/bge-reranker-base` | ~1.1 GB PyTorch | ~1.2 GB | Requires `uv sync --extra gpu-rerank` | Dedicated GPU servers |
| **`NONE`** | Disabled | 0 MB | 0 MB | 0 ms | Pure RRF / debugging |

Pre-warm the ONNX model anytime (including before offline/Docker runs):
```bash
ekip pull-reranker
# Or ultra-light TinyBERT:
ekip pull-reranker --model ms-marco-TinyBERT-L-2-v2
```

---

## 5. Fail-Fast Stage Diagnostics (Zero Mindless Retries)

Every critical stage (`Vector Indexing`, `Vector Retrieval`, `Semantic Chunking`, `Cross-Encoder Reranking`, `Query Classification`, `Answer Synthesis`, `Bounded Agent`) is guarded with fail-fast diagnostics (`app/core/errors.py`):
- **No blind retry loops**: Fatal errors (e.g., embedding dimension mismatch after switching from Local to Hosted models, invalid `GEMINI_API_KEY`, 429 quota limit) halt immediately.
- **Clear stage identification**: Both Streamlit UI and API responses identify the exact failing stage, underlying error type, and an actionable fix (e.g., *"Run `ekip reset --force` and re-index your documents"*).
- **Non-fatal stage degradation**: If optional enhancements (Semantic splitting or Cross-Encoder reranking) fail transiently, EKIP logs a single diagnostic warning and gracefully degrades to Structural Splitting or Stage-1 RRF order without crashing the user's query.

---

## 6. Configuration Reference (`.env`)

```dotenv
# Chunking
CHUNKING_STRATEGY=HYBRID                # HYBRID | DOCUMENT_AWARE | SEMANTIC | RECURSIVE
SEMANTIC_BREAKPOINT_PERCENTILE=90.0
MIN_CHUNK_SIZE=120
PREPEND_SECTION_CONTEXT=true

# Hybrid Search (BM25 + Vector RRF)
ENABLE_HYBRID_SEARCH=true
HYBRID_VECTOR_WEIGHT=0.6
HYBRID_BM25_WEIGHT=0.4
HYBRID_RRF_K=60
RETRIEVAL_CANDIDATE_MULTIPLIER=4
RETRIEVAL_VECTOR_FLOOR=0.20

# Cross-Encoder Reranking
ENABLE_RERANKER=true
RERANKER_BACKEND=FLASHRANK              # FLASHRANK | CROSS_ENCODER | NONE
RERANKER_MODEL=ms-marco-MiniLM-L-12-v2
RERANKER_MIN_SCORE=0.15
RERANKER_CACHE_DIR=./data/models/reranker
```
