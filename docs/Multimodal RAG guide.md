# Multimodal RAG Engineering Guide

> **Engineering Knowledge Intelligence Platform (EKIP)**  
> Comprehensive guide to multimodal document ingestion, vision-language model synthesis, unified vector retrieval, and visual provenance citations.

---

## 1. Executive Summary

Modern engineering documents (runbooks, RFCs, system architecture designs, and post-mortems) are inherently **visual**. Critical technical specifications are rarely presented in pure prose; they reside in:
- **Topology & Architecture Schematics**: Microservices, VPC boundaries, gateways, database clusters, and message queues.
- **Flowcharts & Sequence Diagrams**: State transitions, circuit-breaker triggers, retry loops, and failover decision diamonds.
- **Performance & Configuration Tables**: Rate limits, timeouts, error code matrices, and memory allocation boundaries.

Traditional text-only RAG pipelines ingest PDFs and Word documents by stripping out all non-textual data, leaving vector databases blind to diagrams and tables. **EKIP Multimodal RAG** solves this problem by integrating a high-performance visual extraction pipeline powered by **PyMuPDF** and modern **Vision-Language Models (VLMs)**, embedding visual representations into a single unified vector space and citing the exact image crops directly in the user interface.

---

## 2. End-to-End Multimodal Pipeline Architecture

The EKIP multimodal engine operates as a four-stage decoupled pipeline:

```mermaid
flowchart TD
    subgraph INGESTION["1. Document Parsing & Visual Extraction"]
        DOC["Uploaded Document (.pdf, .docx, .md)"]
        PYMUPDF["PyMuPDF (fitz) Engine"]
        DOC --> PYMUPDF
        PYMUPDF -->|"Raster Images"| CROP1["Embedded PNG/JPEG Extraction"]
        PYMUPDF -->|"Vector Drawings (>15 paths)"| RENDER["Pixmap Rasterization (150 DPI)"]
        PYMUPDF -->|"Tables Detected"| TABLER["Table Region Crop"]
        DOC -->|"DOCX Unpacker"| DOCXCROP["Media Stream Extraction"]
        DOC -->|"MD Parser"| MDIMG["Local Image Asset Resolution"]
    end

    subgraph DISK_PERSIST["2. Image Persistence & Provenance"]
        CROP1 & RENDER & TABLER & DOCXCROP & MDIMG --> FILTER{"Dimension Filter (>=100x100px)"}
        FILTER -->|"Valid Crop"| STORE["data/uploaded_docs/<archive>/images/"]
        FILTER -->|"Below Min Dimensions"| DISCARD["Ignored (Icons/Decorations)"]
    end

    subgraph VLM_LAYER["3. Semantic Vision Synthesis & Caching"]
        STORE --> CACHE{"Check .desc.json Cache"}
        CACHE -->|"Cache Hit"| FAST["Load Cached Markdown"]
        CACHE -->|"Cache Miss"| VLM["Vision-Language Model (Gemini / Ollama)"]
        VLM -->|"Markdown Table / Diagram Walkthrough"| WRITECACHE["Write .desc.json Cache"]
        WRITECACHE --> CHUNK_GEN["Assemble Visual Document Chunk"]
        FAST --> CHUNK_GEN
    end

    subgraph RETRIEVAL["4. Unified Vector Space & Provenance"]
        CHUNK_GEN --> CHROMA[("ChromaDB Vector Store\n(Text + Visual Chunks)")]
        QUERY["User Technical Query"] --> RETRIEVER["Ensemble Dense Retriever"]
        CHROMA --> RETRIEVER
        RETRIEVER --> PROMPT["Context Assembly with [TABLE]/[FLOWCHART] Tags"]
        PROMPT --> LLM["RAG Generation Chain"]
        LLM --> CIT_ENRICH["Citation Visual Metadata Enrichment"]
        CIT_ENRICH --> UI["Streamlit UI (Answer + Inline Image Render)"]
    end
```

---

## 3. Why VLM + PyMuPDF Beats CLIP for Engineering Docs

During architectural evaluation, two primary approaches were benchmarked:

| Evaluation Dimension | CLIP / Dual-Encoder Embeddings | EKIP VLM + PyMuPDF Approach |
|:---------------------|:--------------------------------|:----------------------------|
| **Table Understanding** | **Fails completely**. CLIP cannot read cell values, column headers, units, or rows. | **Flawless**. VLM transcribes complex multi-row tables into clean Markdown tables. |
| **Complex Diagrams** | **Poor**. Yields vague holistic tags (e.g., "diagram, flowchart, computer"). | **Dense**. Breaks down nodes, arrows, decision diamonds, failover branches, and protocols. |
| **Vector Space** | **Split vector spaces**. Requires separate text and image stores or projection layers. | **Unified vector space**. Visual descriptions embed identically to prose text. |
| **Answer Synthesis** | Model cannot read CLIP vectors to answer fine-grained questions. | Context chunks provide complete textual facts for the generator LLM. |
| **Visual Provenance** | Returns whole image without explaining which part answers the query. | Returns exact image crop with page number, element type badge, and transcript. |

---

## 4. Extraction Subsystem Details

### 4.1 PyMuPDF Vector Drawing & Table Detection
PyMuPDF provides native bindings for rendering and inspecting PDF page internals:
1. **Embedded Raster Images**: Extracted via `page.get_images()`. If the extracted bitmap exceeds `settings.min_image_dimension` (default: 100px), it is saved as an isolated PNG.
2. **Vector Diagrams & Flowcharts**: Many technical diagrams (e.g., Draw.io, Mermaid, or Lucidchart exports) are drawn using PDF vector commands rather than embedded bitmaps. EKIP inspects `page.get_drawings()`. If a page contains more than 15 vector paths, EKIP renders the page via `page.get_pixmap(dpi=150)` to capture the full flowchart without loss of line clarity.
3. **Table Structures**: `page.find_tables()` identifies tabulations and renders the visual crop, classifying the element as `ElementType.TABLE`.

### 4.2 Word (.docx) & Markdown Visuals
- **DOCX**: Unpacks the `word/media/` archive stream, extracting technical figures while filtering out tiny bullet icons.
- **Markdown**: Scans for `![alt](path)` syntax, resolves paths relative to the document, and verifies image presence on disk.

---

## 5. Vision-Language Model (VLM) Synthesis Layer

Once image crops are persisted on disk, the descriptor passes the base64-encoded image to the configured Vision model using a specialized engineering prompt:

```text
You are an expert engineering document analyzer. Analyze this technical image 
(architecture diagram, flowchart, sequence diagram, table, or system screenshot).
1. If it is a TABLE: Output a complete, well-formatted Markdown table with all columns, 
   rows, units, and values.
2. If it is a FLOWCHART or SEQUENCE DIAGRAM: Describe all components, communication 
   protocols (HTTP, gRPC, Kafka), data flow directions, decision diamonds, and failure branches.
3. If it is an ARCHITECTURE SCHEMATIC: Describe all services, database clusters, VPCs, 
   and network paths.
4. If it is a SCREENSHOT or METRIC GRAPH: Detail all displayed metrics, axes, and states.
Provide a dense, structured, factual description for technical search and citation.
```

### 5.1 Local Disk Caching (`.desc.json`)
Every analyzed image generates an accompanying `.desc.json` file alongside the image crop:
```json
{
  "description": "| Tier | Rate Limit | Timeout |\n|---|---|---|\n| Free | 10 req/s | 5s |\n| Enterprise | 500 req/s | 30s |",
  "element_type": "table"
}
```
When re-indexing or querying documents, EKIP checks for the cache file. If found, VLM inference is skipped entirely, ensuring **zero unnecessary API costs or GPU latency**.

---

## 6. Model Selection & Hardware Configuration

EKIP supports both hosted cloud APIs (zero GPU requirement) and local offline inference via Ollama.

### 6.1 Recommended Setup for NVIDIA RTX 4050 (6GB VRAM, 24GB DDR5 RAM)
- **Primary Model**: `qwen2.5-vl:3b`
  - **VRAM footprint**: ~3.2 GB (fits comfortably in 6GB VRAM leaving headroom for OS and vector embeddings).
  - **Capabilities**: Exceptional tabular OCR, multilingual understanding, arrow and protocol path tracking.
  - **Inference Speed**: ~2-4 seconds per diagram.

### 6.2 Lightweight Fallback for CPU / Low-RAM Devices
- **Fallback Model**: `moondream2`
  - **Memory footprint**: ~1.7 GB total RAM.
  - **Capabilities**: Fast image captioning and general structure extraction.
  - **Hardware**: Runs comfortably on 4-core CPUs without dedicated GPUs.

### 6.3 Free Cloud Option
- **Hosted Model**: `gemini-3.1-flash-lite` (Google AI Studio Free Tier).
  - High-speed multimodal inference at zero local compute overhead.

### Model Benchmark Matrix

| Model | Deployment | VRAM / RAM | Processing Speed | Diagram Quality | Table Quality |
|:------|:-----------|:-----------|:-----------------|:----------------|:--------------|
| **Gemini 3.1 Flash Lite** | Hosted (Free API) | 0 GB local | ~1.5s / image | Outstanding | Outstanding |
| **Qwen 2.5-VL (3B)** | Local (Ollama) | 3.2 GB VRAM | ~2.5s / image | Excellent | Excellent |
| **Moondream2** | Local (Ollama) | 1.7 GB RAM | ~3.0s (CPU) | Good | Fair |

---

## 7. Setup & Execution Commands

### 7.1 Pull Local Vision Models via CLI
EKIP provides automated downloader scripts and CLI integrations:

```bash
# Pull the recommended Qwen2.5-VL 3B model (RTX 4050 6GB recommended):
ekip pull-vision

# Pull both primary and fallback models:
ekip pull-vision --all

# Or run the Windows batch script:
scripts\pull_vision_models.bat
```

### 7.2 Configure `.env`
To toggle between local and hosted multimodal engines, update your `.env` configuration:

```ini
# Enable Multimodal RAG
ENABLE_MULTIMODAL=true
MIN_IMAGE_DIMENSION=100

# Hosted Mode (Free Gemini API)
VISION_ENGINE=HOSTED
VISION_MODEL=gemini-3.1-flash-lite

# Local Offline Mode (Ollama)
# VISION_ENGINE=LOCAL
# VISION_MODEL=qwen2.5-vl:3b
```

---

## 8. Verifiable Citations with Inline Visual Crops

When a technical query targets information located within a diagram or table:
1. ChromaDB retrieves the visual chunk based on semantic matching with the VLM description.
2. The context builder tags the chunk with provenance: `[TABLE p.3]` or `[FLOWCHART p.7]`.
3. The generator synthesizes the answer, citing the document and section.
4. EKIP's citation enricher (`_enrich_citations`) attaches `image_path`, `page_number`, and `element_type` to the citation object.
5. In the Streamlit UI, the citation expander displays:
   - Category Badge: `[TABLE]`, `[FLOWCHART]`, or `[ARCHITECTURE_DIAGRAM]`.
   - Source document and page number.
   - Verifiable passage excerpt.
   - **Inline Image Crop**: Rendered directly via `st.image()` for instant visual verification.

---

## 9. Quality Assurance & Verification

The multimodal subsystem is covered by automated unit tests validating extraction, VLM mocking, caching, chunk generation, and citation enrichment:

```bash
# Run isolated multimodal tests:
uv run pytest tests/unit/test_multimodal.py

# Run full project test suite:
ekip test

# Run strict type checking:
ekip test --safe

# Run code linter:
ekip test --lint
```
