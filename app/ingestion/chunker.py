"""app.ingestion.chunker — Document-aware & semantic text splitter.

Splits loaded engineering documents using format-aware structure rules
(Markdown headers with breadcrumbs, atomic code-fence and table preservation,
JSON/YAML/HTML structure splitting, numbered prose sections) with optional
embedding-driven semantic breakpoint refinement on oversized prose sections.

Usage:
    from app.ingestion.chunker import chunk_documents
    chunks = chunk_documents(docs)
"""

import json
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter, RecursiveJsonSplitter
from langsmith import traceable

from app.core.config import ChunkingStrategy, EngineType, settings
from app.core.errors import classify_error_remediation
from app.core.logging import get_logger
from app.core.tracing import (
    META_CHUNKS_COUNT,
    META_MODULE,
    RUN_TYPE_CHAIN,
    TAG_EKIP,
    TAG_INGESTION,
    add_trace_metadata,
    add_trace_tags,
)
from app.ingestion.semantic_chunker import semantic_split_text

logger = get_logger(__name__)

DEFAULT_TITLE: str = "Untitled Document"
DEFAULT_SECTION: str = "Overview"
HEADING_REGEX = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
TITLE_REGEX = re.compile(r"^#\s+(.+)$", re.MULTILINE)
FENCE_REGEX = re.compile(r"^\s*(```|~~~)")
TABLE_LINE_REGEX = re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)
YAML_KEY_REGEX = re.compile(r"^([a-zA-Z0-9_.-]+):\s*")
NUMBERED_HEADING_REGEX = re.compile(r"^(?:Section\s+)?\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80}$")


def extract_title(doc: Document) -> str:
    """Extract document title from the first top-level heading or filename.

    Args:
        doc: Source Document object.

    Returns:
        Extracted or derived document title.
    """
    first_h1 = TITLE_REGEX.search(doc.page_content)
    if first_h1:
        return first_h1.group(1).strip()

    source = doc.metadata.get("source", "")
    if source:
        stem = Path(source).stem
        cleaned = stem.replace("_", " ").replace("-", " ")
        return cleaned.title()

    return DEFAULT_TITLE


def extract_section(
    text: str,
    position: int,
    default_section: str = DEFAULT_SECTION,
) -> str:
    """Find the nearest markdown heading at or above a character position.

    Args:
        text: Full document text.
        position: Character index where chunk begins.
        default_section: Fallback section name when no heading precedes position.

    Returns:
        Heading title of the nearest section.
    """
    headings = [m for m in HEADING_REGEX.finditer(text) if m.start() <= position + 5]
    if not headings:
        return default_section

    nearest_heading = headings[-1]
    return nearest_heading.group(2).strip()


def _generate_chunk_id(source_name: str, index: int) -> str:
    """Generate a deterministic, unique chunk ID.

    Args:
        source_name: Source file name.
        index: 1-based sequential index of the chunk.

    Returns:
        Unique chunk ID string, e.g. 'auth_guide_001'.
    """
    stem = Path(source_name).stem if source_name else "doc"
    clean_stem = re.sub(r"[^a-zA-Z0-9_]", "_", stem).strip("_").lower()
    prefix = clean_stem if clean_stem else "doc"
    return f"{prefix}_{index:03d}"


def _split_markdown_sections(text: str) -> list[tuple[str, str, str]]:
    """Split Markdown text into (section, hierarchy, content) tuples ignoring code fences.

    Merges header-only prelude lines (e.g. '# Title' immediately followed by '## Intro')
    into the first substantive section so title-only stub chunks are never emitted.

    Args:
        text: Full Markdown document text.

    Returns:
        List of (nearest_heading, breadcrumb_hierarchy, section_body) tuples.
    """
    sections: list[tuple[str, str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    in_fence = False

    def _has_body(lines: list[str]) -> bool:
        return any(ln.strip() and not HEADING_REGEX.match(ln) for ln in lines)

    def _flush() -> None:
        body = "\n".join(current_lines).strip()
        if not body:
            return
        sec = heading_stack[-1][1] if heading_stack else DEFAULT_SECTION
        hier = " > ".join(h[1] for h in heading_stack) if heading_stack else DEFAULT_SECTION
        sections.append((sec, hier, body))

    for line in text.splitlines():
        if FENCE_REGEX.match(line):
            in_fence = not in_fence
            current_lines.append(line)
            continue

        match = HEADING_REGEX.match(line) if not in_fence else None
        if match:
            if _has_body(current_lines):
                _flush()
                current_lines = [line]
            else:
                current_lines.append(line)
            level = len(match.group(1))
            heading_text = match.group(2).strip()
            heading_stack = [h for h in heading_stack if h[0] < level]
            heading_stack.append((level, heading_text))
        else:
            current_lines.append(line)

    _flush()
    return sections


def _split_atomic_blocks(section_text: str) -> list[tuple[str, bool]]:
    """Partition section text into atomic blocks marking code fences and tables indivisible.

    Args:
        section_text: Text belonging to a single document section.

    Returns:
        List of (block_text, is_atomic) tuples where is_atomic=True for code/tables.
    """
    blocks: list[tuple[str, bool]] = []
    buf: list[str] = []
    mode = "prose"  # "prose" | "fence" | "table"

    def _flush(is_atomic: bool) -> None:
        text = "\n".join(buf).strip()
        if text:
            blocks.append((text, is_atomic))
        buf.clear()

    for line in section_text.splitlines():
        if mode == "fence":
            buf.append(line)
            if FENCE_REGEX.match(line):
                _flush(True)
                mode = "prose"
            continue

        if FENCE_REGEX.match(line):
            _flush(mode == "table")
            mode = "fence"
            buf.append(line)
        elif TABLE_LINE_REGEX.match(line):
            if mode != "table":
                _flush(False)
                mode = "table"
            buf.append(line)
        elif not line.strip():
            _flush(mode == "table")
            mode = "prose"
        else:
            if mode == "table":
                _flush(True)
                mode = "prose"
            buf.append(line)

    _flush(mode in ("fence", "table"))
    return blocks


def _split_json_sections(text: str, chunk_size: int) -> list[tuple[str, str, str]]:
    """Split JSON content along logical object boundaries.

    Args:
        text: Raw JSON document string.
        chunk_size: Maximum character size per JSON chunk.

    Returns:
        List of (section, hierarchy, body) tuples.
    """
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [(DEFAULT_SECTION, DEFAULT_SECTION, text)]

    if isinstance(parsed, dict):
        splitter = RecursiveJsonSplitter(max_chunk_size=max(chunk_size, 100))
        chunks = splitter.split_json(json_data=parsed, convert_lists=True)
        results: list[tuple[str, str, str]] = []
        for idx, item in enumerate(chunks, start=1):
            top_key = next(iter(item.keys()), f"Block {idx}") if isinstance(item, dict) else "JSON"
            serialized = json.dumps(item, indent=2)
            results.append((str(top_key), f"JSON > {top_key}", serialized))
        return results

    return [(DEFAULT_SECTION, DEFAULT_SECTION, text)]


def _split_yaml_sections(text: str) -> list[tuple[str, str, str]]:
    """Split YAML document along top-level configuration keys.

    Args:
        text: Raw YAML document string.

    Returns:
        List of (section, hierarchy, body) tuples.
    """
    sections: list[tuple[str, str, str]] = []
    current_key = DEFAULT_SECTION
    buf: list[str] = []

    for line in text.splitlines():
        match = YAML_KEY_REGEX.match(line)
        if match and not line.startswith(" "):
            if buf:
                body = "\n".join(buf).strip()
                if body:
                    sections.append((current_key, f"YAML > {current_key}", body))
            current_key = match.group(1)
            buf = [line]
        else:
            buf.append(line)

    if buf:
        body = "\n".join(buf).strip()
        if body:
            sections.append((current_key, f"YAML > {current_key}", body))
    return sections or [(DEFAULT_SECTION, DEFAULT_SECTION, text)]


def _split_prose_sections(text: str) -> list[tuple[str, str, str]]:
    """Split plain prose/PDF/DOCX text along numbered headings or paragraph boundaries.

    Args:
        text: Raw prose text.

    Returns:
        List of (section, hierarchy, body) tuples.
    """
    if HEADING_REGEX.search(text):
        return _split_markdown_sections(text)

    sections: list[tuple[str, str, str]] = []
    current_section = DEFAULT_SECTION
    buf: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if NUMBERED_HEADING_REGEX.match(stripped):
            body = "\n".join(buf).strip()
            if body:
                sections.append((current_section, current_section, body))
            current_section = stripped
            buf = [line]
        else:
            buf.append(line)

    body = "\n".join(buf).strip()
    if body:
        sections.append((current_section, current_section, body))
    return sections or [(DEFAULT_SECTION, DEFAULT_SECTION, text)]


def _extract_document_sections(
    doc: Document,
    chunk_size: int,
) -> list[tuple[str, str, str]]:
    """Dispatch document to the appropriate structural section splitter by extension.

    Args:
        doc: Loaded LangChain Document.
        chunk_size: Target chunk character size.

    Returns:
        List of (section, hierarchy, section_text) tuples.
    """
    ext = str(doc.metadata.get("extension", "")).lower().lstrip(".")
    if not ext and doc.metadata.get("source"):
        ext = Path(str(doc.metadata["source"])).suffix.lower().lstrip(".")

    if ext in ("md", "markdown", "rst"):
        return _split_markdown_sections(doc.page_content)
    if ext == "json":
        return _split_json_sections(doc.page_content, chunk_size)
    if ext in ("yaml", "yml"):
        return _split_yaml_sections(doc.page_content)
    return _split_prose_sections(doc.page_content)


def _resolve_semantic_embeddings(
    strategy: ChunkingStrategy,
    embeddings: Embeddings | None,
) -> Embeddings | None:
    """Lazily resolve embeddings for semantic chunking with fail-fast guard.

    Args:
        strategy: Active ChunkingStrategy mode.
        embeddings: Optional pre-instantiated Embeddings object.

    Returns:
        Embeddings instance if available, otherwise None for graceful fallback.
    """
    if strategy not in (ChunkingStrategy.HYBRID, ChunkingStrategy.SEMANTIC):
        return None
    if embeddings is not None:
        return embeddings
    if settings.embedding_engine == EngineType.HOSTED and not settings.gemini_api_key:
        logger.warning(
            "[Stage: Semantic Chunking] GEMINI_API_KEY not configured; "
            "using document-aware splitting without embedding calls."
        )
        return None
    try:
        from app.ingestion.indexer import get_embedding_model

        return get_embedding_model()
    except Exception as exc:
        hint = classify_error_remediation(exc)
        logger.warning(
            f"[Stage: Semantic Chunking] Failed to initialize embeddings ({exc}); "
            f"falling back to document-aware splitting. {hint}"
        )
        return None


def _split_oversized_block(
    block: str,
    is_atomic: bool,
    splitter: RecursiveCharacterTextSplitter,
    strategy: ChunkingStrategy,
    embeddings: Embeddings | None,
    chunk_size: int,
    circuit_breaker: dict[str, bool] | None = None,
) -> list[str]:
    """Split a single block exceeding chunk_size using semantic or recursive splitting.

    If a batch circuit breaker is supplied and semantic embedding fails once,
    the breaker trips immediately so remaining blocks skip API calls cleanly.

    Args:
        block: Text block exceeding chunk_size.
        is_atomic: Whether the block is a code fence or Markdown table.
        splitter: Configured fallback RecursiveCharacterTextSplitter.
        strategy: Active ChunkingStrategy.
        embeddings: Optional Embeddings model for semantic breakpoint splitting.
        chunk_size: Maximum character size per chunk.
        circuit_breaker: Optional mutable dict `{"tripped": bool}` shared across a batch.

    Returns:
        List of bounded chunk strings.
    """
    breaker_open = bool(circuit_breaker and circuit_breaker.get("tripped"))
    if (
        not is_atomic
        and not breaker_open
        and embeddings is not None
        and strategy in (ChunkingStrategy.HYBRID, ChunkingStrategy.SEMANTIC)
    ):
        try:
            return semantic_split_text(
                block,
                embeddings=embeddings,
                max_chunk_size=chunk_size,
                min_chunk_size=min(settings.min_chunk_size, max(chunk_size // 3, 20)),
                percentile_threshold=settings.semantic_breakpoint_percentile,
            )
        except Exception as exc:
            if circuit_breaker is not None:
                circuit_breaker["tripped"] = True
            hint = classify_error_remediation(exc)
            logger.warning(
                f"[Stage: Semantic Chunking] Circuit breaker tripped ({exc}); "
                f"skipping semantic embeddings for remaining blocks and falling back to "
                f"document-aware splitting without retrying. {hint}"
            )
    return splitter.split_text(block)


def _pack_section_blocks(
    section_text: str,
    splitter: RecursiveCharacterTextSplitter,
    chunk_size: int,
    strategy: ChunkingStrategy,
    embeddings: Embeddings | None,
    circuit_breaker: dict[str, bool] | None = None,
) -> list[str]:
    """Pack atomic blocks inside a section into bounded chunks without breaking code/tables.

    Args:
        section_text: Content of a document section.
        splitter: Fallback recursive text splitter.
        chunk_size: Target maximum chunk length in characters.
        strategy: Active ChunkingStrategy.
        embeddings: Optional embeddings model for oversized prose refinement.
        circuit_breaker: Optional batch-shared circuit breaker dictionary.

    Returns:
        List of packed text chunks.
    """
    atomic_blocks = _split_atomic_blocks(section_text)
    chunks: list[str] = []
    current = ""

    for block, is_atomic in atomic_blocks:
        if len(block) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(
                _split_oversized_block(
                    block,
                    is_atomic,
                    splitter,
                    strategy,
                    embeddings,
                    chunk_size,
                    circuit_breaker=circuit_breaker,
                )
            )
            continue

        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = block

    if current:
        chunks.append(current)
    return chunks


def _build_chunk_document(
    doc: Document,
    chunk_text: str,
    title: str,
    section: str,
    hierarchy: str,
    index: int,
    strategy: ChunkingStrategy,
    max_allowed_len: int,
) -> Document:
    """Construct a chunk Document with optional contextual prefix and rich metadata.

    Args:
        doc: Original parent Document.
        chunk_text: Chunk body text.
        title: Extracted document title.
        section: Nearest section heading.
        hierarchy: Full hierarchical heading breadcrumb.
        index: 1-based sequential chunk index.
        strategy: Chunking strategy name used.
        max_allowed_len: Strict upper character limit (chunk_size + chunk_overlap).

    Returns:
        Enriched LangChain Document chunk.
    """
    source = str(doc.metadata.get("source", ""))
    final_text = chunk_text
    if settings.prepend_section_context and hierarchy and not chunk_text.startswith("#"):
        prefix = f"[{title} | {hierarchy}]\n"
        if len(prefix) + len(chunk_text) <= max_allowed_len:
            final_text = f"{prefix}{chunk_text}"

    metadata = dict(doc.metadata)
    metadata["source"] = source
    metadata["title"] = title
    metadata["section"] = section
    metadata["section_hierarchy"] = hierarchy
    metadata["chunk_id"] = _generate_chunk_id(source, index)
    metadata["chunk_strategy"] = strategy.value
    metadata["has_code_block"] = "```" in chunk_text or "~~~" in chunk_text
    metadata["has_table"] = bool(TABLE_LINE_REGEX.search(chunk_text))
    return Document(page_content=final_text, metadata=metadata)


def _chunk_document_recursive(
    doc: Document,
    text_splitter: RecursiveCharacterTextSplitter,
    title: str,
) -> list[Document]:
    """Legacy recursive character chunking preserving exact backward compatibility.

    Args:
        doc: Source Document object.
        text_splitter: Configured RecursiveCharacterTextSplitter instance.
        title: Extracted document title.

    Returns:
        List of chunk Document objects.
    """
    source = str(doc.metadata.get("source", ""))
    raw_chunks = text_splitter.split_text(doc.page_content)
    chunked_docs: list[Document] = []
    search_cursor = 0

    for idx, chunk_text in enumerate(raw_chunks, start=1):
        found_pos = doc.page_content.find(chunk_text[:50], search_cursor)
        pos = found_pos if found_pos != -1 else search_cursor
        search_cursor = pos

        section = extract_section(doc.page_content, pos)
        metadata = dict(doc.metadata)
        metadata["source"] = source
        metadata["title"] = title
        metadata["section"] = section
        metadata["section_hierarchy"] = section
        metadata["chunk_id"] = _generate_chunk_id(source, idx)
        metadata["chunk_strategy"] = ChunkingStrategy.RECURSIVE.value
        chunked_docs.append(Document(page_content=chunk_text, metadata=metadata))

    return chunked_docs


@traceable(
    name="ingestion.chunk_document",
    run_type=RUN_TYPE_CHAIN,
    tags=[TAG_EKIP, TAG_INGESTION, "chunk_doc"],
    metadata={META_MODULE: "app.ingestion.chunker"},
)
def chunk_document(
    doc: Document,
    text_splitter: RecursiveCharacterTextSplitter,
    strategy: ChunkingStrategy | None = None,
    embeddings: Embeddings | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    circuit_breaker: dict[str, bool] | None = None,
) -> list[Document]:
    """Split a single Document into chunks with structure and semantic awareness.

    Args:
        doc: Source Document object.
        text_splitter: Configured RecursiveCharacterTextSplitter fallback instance.
        strategy: Optional chunking strategy override.
        embeddings: Optional Embeddings instance for semantic breakpoint splitting.
        chunk_size: Optional maximum chunk character size.
        chunk_overlap: Optional overlap size for ceiling calculations.
        circuit_breaker: Optional batch-shared circuit breaker dictionary.

    Returns:
        List of chunk Document objects with source, title, section, and chunk_id.
    """
    if not doc.page_content.strip():
        return []

    active_strategy = strategy or settings.chunking_strategy
    title = extract_title(doc)
    if active_strategy == ChunkingStrategy.RECURSIVE:
        return _chunk_document_recursive(doc, text_splitter, title)

    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    max_allowed = size + overlap

    sections = _extract_document_sections(doc, size)
    breaker_open = bool(circuit_breaker and circuit_breaker.get("tripped"))
    needs_semantic = not breaker_open and any(len(body) > size for _, _, body in sections)
    resolved_emb = (
        _resolve_semantic_embeddings(active_strategy, embeddings) if needs_semantic else None
    )

    chunked_docs: list[Document] = []
    chunk_idx = 1
    for sec, hier, body in sections:
        packed = _pack_section_blocks(
            body,
            text_splitter,
            size,
            active_strategy,
            resolved_emb,
            circuit_breaker=circuit_breaker,
        )
        for text_piece in packed:
            chunked_docs.append(
                _build_chunk_document(
                    doc, text_piece, title, sec, hier, chunk_idx, active_strategy, max_allowed
                )
            )
            chunk_idx += 1

    return chunked_docs


@traceable(
    name="ingestion.chunk_documents",
    run_type=RUN_TYPE_CHAIN,
    tags=[TAG_EKIP, TAG_INGESTION, "chunker"],
    metadata={META_MODULE: "app.ingestion.chunker"},
)
def chunk_documents(
    docs: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    strategy: ChunkingStrategy | None = None,
    embeddings: Embeddings | None = None,
) -> list[Document]:
    """Split a list of documents into chunks with rich structural and semantic metadata.

    Args:
        docs: List of Document objects from loaders.
        chunk_size: Optional override for chunk size. Defaults to settings.chunk_size.
        chunk_overlap: Optional override for chunk overlap. Defaults to settings.chunk_overlap.
        strategy: Optional ChunkingStrategy override. Defaults to settings.chunking_strategy.
        embeddings: Optional Embeddings instance for semantic breakpoint splitting.

    Returns:
        List of all chunk Documents with source, title, section, and chunk_id.
    """
    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    active_strategy = strategy or settings.chunking_strategy

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        length_function=len,
    )

    circuit_breaker: dict[str, bool] = {"tripped": False}
    all_chunks: list[Document] = []
    for doc in docs:
        all_chunks.extend(
            chunk_document(
                doc,
                splitter,
                strategy=active_strategy,
                embeddings=embeddings,
                chunk_size=size,
                chunk_overlap=overlap,
                circuit_breaker=circuit_breaker,
            )
        )

    add_trace_tags([f"chunks_produced:{len(all_chunks)}", f"strategy:{active_strategy.value}"])
    add_trace_metadata(
        {
            META_CHUNKS_COUNT: len(all_chunks),
            "docs_input": len(docs),
            "chunk_size": size,
            "chunk_overlap": overlap,
            "chunking_strategy": active_strategy.value,
            "semantic_breaker_tripped": circuit_breaker["tripped"],
        }
    )
    return all_chunks
