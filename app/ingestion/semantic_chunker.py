"""app.ingestion.semantic_chunker — Embedding-driven semantic breakpoint splitter.

Splits oversized unstructured prose into semantically coherent chunks by
measuring cosine distance between adjacent sentence windows and breaking
at statistically significant topic shifts.

Usage:
    from app.ingestion.semantic_chunker import semantic_split_text
    chunks = semantic_split_text(long_text, embeddings, max_chunk_size=1000)
"""

import math
import re

from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable

from app.core.tracing import (
    META_MODULE,
    RUN_TYPE_CHAIN,
    TAG_EKIP,
    TAG_INGESTION,
    add_trace_metadata,
)

DEFAULT_BUFFER_SIZE: int = 1
DEFAULT_BREAKPOINT_PERCENTILE: float = 90.0
DEFAULT_MIN_CHUNK_SIZE: int = 120

# Protect common abbreviations before splitting sentences
_ABBREV_PATTERN = re.compile(
    r"\b(?:e\.g|i\.e|vs|etc|fig|dr|mr|ms|prof|no|approx)\.",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'`(\[-])")


def _split_paragraph_sentences(paragraph: str) -> list[str]:
    """Split a single paragraph into sentences while protecting abbreviations.

    Args:
        paragraph: Single non-empty paragraph text.

    Returns:
        List of cleaned sentence strings.
    """
    placeholder_map: dict[str, str] = {}

    def _mask(match: re.Match[str]) -> str:
        token = f"__ABBR_{len(placeholder_map)}__"
        placeholder_map[token] = match.group(0)
        return token

    masked = _ABBREV_PATTERN.sub(_mask, paragraph)
    sentences: list[str] = []
    for part in _SENTENCE_SPLIT_PATTERN.split(masked):
        restored = part
        for token, original in placeholder_map.items():
            restored = restored.replace(token, original)
        cleaned = restored.strip()
        if cleaned:
            sentences.append(cleaned)
    return sentences


def split_into_sentences(text: str) -> list[str]:
    """Split engineering prose into sentences while preserving versions and abbreviations.

    Args:
        text: Input text block to segment into sentences.

    Returns:
        List of non-empty sentence strings in original order.
    """
    if not text or not text.strip():
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
    sentences: list[str] = []
    for para in paragraphs:
        sentences.extend(_split_paragraph_sentences(para))
    return sentences


def _build_sentence_windows(
    sentences: list[str],
    buffer_size: int = DEFAULT_BUFFER_SIZE,
) -> list[str]:
    """Build sliding contextual windows around each sentence for stable embeddings.

    Args:
        sentences: Ordered list of sentences.
        buffer_size: Number of neighboring sentences to include on each side.

    Returns:
        List of contextual window strings aligned 1:1 with sentences.
    """
    total = len(sentences)
    windows: list[str] = []
    for idx in range(total):
        start = max(0, idx - buffer_size)
        end = min(total, idx + buffer_size + 1)
        windows.append(" ".join(sentences[start:end]))
    return windows


def _cosine_distance(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine distance (1 - cosine_similarity) between two vectors.

    Args:
        vec_a: First embedding vector.
        vec_b: Second embedding vector.

    Returns:
        Cosine distance in [0.0, 2.0]; returns 1.0 if either vector has zero norm.
    """
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=False))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    similarity = max(-1.0, min(1.0, dot / (norm_a * norm_b)))
    return 1.0 - similarity


def _compute_percentile(values: list[float], percentile: float) -> float:
    """Compute linear-interpolated percentile value without external math libraries.

    Args:
        values: Non-empty sequence of numeric values.
        percentile: Target percentile in [0.0, 100.0].

    Returns:
        Interpolated percentile threshold.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]

    clamped = max(0.0, min(100.0, percentile))
    rank = (clamped / 100.0) * (len(ordered) - 1)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    if lower == upper:
        return ordered[lower]
    fraction = rank - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _group_sentences_by_breakpoints(
    sentences: list[str],
    distances: list[float],
    threshold: float,
) -> list[str]:
    """Group consecutive sentences into segments split where distance >= threshold.

    Args:
        sentences: Ordered list of sentences.
        distances: Adjacent cosine distances (length == len(sentences) - 1).
        threshold: Distance threshold triggering a semantic chunk boundary.

    Returns:
        List of grouped text segments.
    """
    if not sentences:
        return []

    segments: list[str] = []
    current: list[str] = [sentences[0]]

    for idx, dist in enumerate(distances):
        if dist >= threshold:
            segments.append(" ".join(current))
            current = [sentences[idx + 1]]
        else:
            current.append(sentences[idx + 1])

    if current:
        segments.append(" ".join(current))
    return segments


def _enforce_chunk_bounds(
    segments: list[str],
    min_size: int,
    max_size: int,
) -> list[str]:
    """Merge tiny orphan segments and recursively split segments exceeding max_size.

    Args:
        segments: Raw semantic text segments.
        min_size: Minimum target character length before merging with neighbor.
        max_size: Strict upper character bound per chunk.

    Returns:
        Bounded list of chunks respecting size constraints.
    """
    merged: list[str] = []
    for seg in segments:
        cleaned = seg.strip()
        if not cleaned:
            continue
        if merged and len(merged[-1]) < min_size and len(merged[-1]) + len(cleaned) + 1 <= max_size:
            merged[-1] = f"{merged[-1]} {cleaned}"
        else:
            merged.append(cleaned)

    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_size,
        chunk_overlap=0,
        length_function=len,
    )
    bounded: list[str] = []
    for seg in merged:
        if len(seg) > max_size:
            bounded.extend(fallback_splitter.split_text(seg))
        else:
            bounded.append(seg)
    return bounded


@traceable(
    name="ingestion.semantic_split",
    run_type=RUN_TYPE_CHAIN,
    tags=[TAG_EKIP, TAG_INGESTION, "semantic_chunker"],
    metadata={META_MODULE: "app.ingestion.semantic_chunker"},
)
def semantic_split_text(
    text: str,
    embeddings: Embeddings,
    max_chunk_size: int,
    min_chunk_size: int = DEFAULT_MIN_CHUNK_SIZE,
    percentile_threshold: float = DEFAULT_BREAKPOINT_PERCENTILE,
) -> list[str]:
    """Split oversized prose along embedding-detected semantic topic boundaries.

    Args:
        text: Oversized prose text to partition semantically.
        embeddings: Configured LangChain Embeddings instance.
        max_chunk_size: Strict maximum character size per resulting chunk.
        min_chunk_size: Minimum character size before merging tiny fragments.
        percentile_threshold: Cosine distance percentile defining topic shifts.

    Returns:
        List of semantically coherent, size-bounded text chunks.
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chunk_size:
        return [cleaned]

    sentences = split_into_sentences(cleaned)
    if len(sentences) <= 2:
        return _enforce_chunk_bounds(sentences or [cleaned], min_chunk_size, max_chunk_size)

    windows = _build_sentence_windows(sentences)
    vectors = embeddings.embed_documents(windows)
    distances = [
        _cosine_distance(vectors[i], vectors[i + 1]) for i in range(len(vectors) - 1)
    ]
    threshold = _compute_percentile(distances, percentile_threshold)

    raw_segments = _group_sentences_by_breakpoints(sentences, distances, threshold)
    chunks = _enforce_chunk_bounds(raw_segments, min_chunk_size, max_chunk_size)

    add_trace_metadata(
        {
            "sentences_count": len(sentences),
            "threshold": round(threshold, 4),
            "segments_produced": len(chunks),
        }
    )
    return chunks
