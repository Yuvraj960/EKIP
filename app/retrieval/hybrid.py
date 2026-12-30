"""app.retrieval.hybrid — Weighted Reciprocal Rank Fusion (RRF) for Hybrid Search.

Combines ranked candidate lists from dense vector similarity search (ChromaDB)
and sparse lexical search (BM25Okapi) into a single deduplicated, scale-invariant
ranking preserving full diagnostic and multimodal metadata.

Usage:
    from app.retrieval.hybrid import reciprocal_rank_fusion
    fused = reciprocal_rank_fusion(vector_hits, bm25_hits, top_n=20)
"""

import hashlib
from typing import Any

from langchain_core.documents import Document
from langsmith import traceable

from app.core.config import settings
from app.core.tracing import (
    META_CHUNKS_COUNT,
    META_LAYER,
    META_MODULE,
    RUN_TYPE_RETRIEVER,
    TAG_EKIP,
    TAG_RETRIEVER,
    add_trace_metadata,
)

METHOD_HYBRID: str = "hybrid"
METHOD_VECTOR: str = "vector"
METHOD_BM25: str = "bm25"


def _build_dedup_key(doc: Document) -> str:
    """Build a deterministic deduplication key for a retrieved chunk.

    Args:
        doc: Retrieved LangChain Document chunk.

    Returns:
        Stable identifier scoped by archive, source, and chunk_id or content hash.
    """
    archive = str(doc.metadata.get("archive_name", ""))
    source = str(doc.metadata.get("source", ""))
    chunk_id = str(doc.metadata.get("chunk_id", ""))
    if chunk_id:
        return f"{archive}|{source}|{chunk_id}"
    content_hash = hashlib.sha256(doc.page_content.strip().encode("utf-8")).hexdigest()[:16]
    return f"{archive}|{source}|{content_hash}"


def _accumulate_ranked_list(
    entries: dict[str, dict[str, Any]],
    ranked_docs: list[tuple[Document, float]],
    weight: float,
    rrf_k: int,
    score_field: str,
    method_flag: str,
) -> None:
    """Accumulate weighted RRF contributions from a single ranked retrieval list.

    Args:
        entries: Mutable accumulator mapping dedup_key to merged candidate record.
        ranked_docs: Ordered list of (Document, raw_score) tuples (best first).
        weight: RRF weight for this retrieval modality.
        rrf_k: RRF smoothing constant (typically 60).
        score_field: Metadata key name for storing this modality's raw score.
        method_flag: Modality label ('vector' or 'bm25').
    """
    for rank, (doc, raw_score) in enumerate(ranked_docs, start=1):
        key = _build_dedup_key(doc)
        rrf_contrib = weight / (rrf_k + rank)

        if key not in entries:
            entries[key] = {
                "doc": doc,
                "rrf_score": 0.0,
                "vector_score": None,
                "bm25_score": None,
                "methods": set(),
            }

        entry = entries[key]
        entry["rrf_score"] += rrf_contrib
        entry["methods"].add(method_flag)

        prev_score = entry[score_field]
        if prev_score is None or float(raw_score) > float(prev_score):
            entry[score_field] = round(float(raw_score), 4)


@traceable(
    name="2.1c Hybrid Fusion (RRF)",
    run_type=RUN_TYPE_RETRIEVER,
    tags=[TAG_EKIP, TAG_RETRIEVER, "hybrid", "rrf"],
    metadata={
        META_MODULE: "app.retrieval.hybrid",
        META_LAYER: "retrieval",
        "step": "2.1c_rrf_fusion",
    },
)
def reciprocal_rank_fusion(
    vector_results: list[tuple[Document, float]],
    bm25_results: list[tuple[Document, float]],
    vector_weight: float | None = None,
    bm25_weight: float | None = None,
    rrf_k: int | None = None,
    top_n: int = 20,
) -> list[Document]:
    """Fuse dense vector and BM25 lexical hits via Weighted Reciprocal Rank Fusion.

    Formula:
        RRF(d) = w_vec / (k + rank_vec(d)) + w_bm25 / (k + rank_bm25(d))

    Args:
        vector_results: Ranked (Document, vector_score) pairs from ChromaDB.
        bm25_results: Ranked (Document, bm25_score) pairs from BM25Okapi.
        vector_weight: Weight for dense vector rankings. Defaults to config.
        bm25_weight: Weight for BM25 lexical rankings. Defaults to config.
        rrf_k: RRF smoothing constant k. Defaults to config (60).
        top_n: Maximum number of fused candidate Documents to return.

    Returns:
        Deduplicated list of Documents sorted by descending RRF score with
        diagnostic metadata (vector_score, bm25_score, rrf_score, retrieval_method).
    """
    w_vec = vector_weight if vector_weight is not None else settings.hybrid_vector_weight
    w_bm25 = bm25_weight if bm25_weight is not None else settings.hybrid_bm25_weight
    k_val = rrf_k if rrf_k is not None else settings.hybrid_rrf_k

    entries: dict[str, dict[str, Any]] = {}
    _accumulate_ranked_list(entries, vector_results, w_vec, k_val, "vector_score", METHOD_VECTOR)
    _accumulate_ranked_list(entries, bm25_results, w_bm25, k_val, "bm25_score", METHOD_BM25)

    ordered = sorted(entries.values(), key=lambda e: e["rrf_score"], reverse=True)[:top_n]
    max_possible_rrf = (w_vec + w_bm25) / (k_val + 1) if (w_vec + w_bm25) > 0 else 1.0

    fused_docs: list[Document] = []
    hybrid_overlap = 0

    for item in ordered:
        methods = item["methods"]
        method_label = METHOD_HYBRID if len(methods) > 1 else next(iter(methods))
        if method_label == METHOD_HYBRID:
            hybrid_overlap += 1

        meta = dict(item["doc"].metadata)
        rrf_score = round(float(item["rrf_score"]), 6)
        meta["rrf_score"] = rrf_score
        meta["vector_score"] = item["vector_score"]
        meta["bm25_score"] = item["bm25_score"]
        meta["retrieval_method"] = method_label
        meta["score"] = (
            item["vector_score"]
            if item["vector_score"] is not None
            else round(min(1.0, rrf_score / max_possible_rrf), 4)
        )
        fused_docs.append(Document(page_content=item["doc"].page_content, metadata=meta))

    add_trace_metadata(
        {
            META_CHUNKS_COUNT: len(fused_docs),
            "vector_input": len(vector_results),
            "bm25_input": len(bm25_results),
            "hybrid_overlap": hybrid_overlap,
            "vector_weight": w_vec,
            "bm25_weight": w_bm25,
            "rrf_k": k_val,
        }
    )
    return fused_docs
