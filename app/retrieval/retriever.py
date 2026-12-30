"""app.retrieval.retriever — 3-Stage Production RAG Retriever.

Executes multi-archive retrieval combining:
  Stage 1a: Dense Vector Search across partitioned ChromaDB sub-databases
  Stage 1b: Engineering-Aware BM25Okapi Lexical Search (per-archive JSON index)
  Stage 1c: Weighted Reciprocal Rank Fusion (RRF)
  Stage 2:  Local ONNX Cross-Encoder Reranking (FlashRank) with relevance gating

Usage:
    from app.retrieval.retriever import retrieve_chunks
    chunks = retrieve_chunks("authentication flow")
"""

from pathlib import Path

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langsmith import traceable

from app.core.config import RerankerBackend, settings
from app.core.errors import PipelineStageError, classify_error_remediation
from app.core.logging import get_logger
from app.core.tracing import (
    META_CHUNKS_COUNT,
    META_LAYER,
    META_MODULE,
    RUN_TYPE_RETRIEVER,
    TAG_EKIP,
    TAG_RETRIEVER,
    add_trace_metadata,
    add_trace_tags,
)
from app.ingestion.archive_manager import CHROMA_SQLITE_FILE
from app.ingestion.indexer import get_vector_store
from app.retrieval.bm25_store import (
    BM25_INDEX_FILENAME,
    BM25IndexStore,
    backfill_bm25_from_chroma,
)
from app.retrieval.hybrid import METHOD_VECTOR, reciprocal_rank_fusion
from app.retrieval.reranker import BaseReranker, rerank_documents

logger = get_logger(__name__)
MIN_CANDIDATE_POOL: int = 20


def _get_sub_database_paths(root: Path) -> list[Path]:
    """Return all existing Chroma sub-database directories containing chroma.sqlite3.

    Args:
        root: Root directory of Chroma persistence.

    Returns:
        List of Path objects for active sub-database directories.
    """
    if not root.exists():
        return []
    return [d for d in root.iterdir() if d.is_dir() and (d / CHROMA_SQLITE_FILE).exists()]


@traceable(
    name="2.1a Vector Retrieval (ChromaDB)",
    run_type=RUN_TYPE_RETRIEVER,
    tags=[TAG_EKIP, TAG_RETRIEVER, "vector"],
    metadata={META_MODULE: "app.retrieval.retriever", "step": "2.1a_vector"},
)
def _query_candidates(
    clean_query: str,
    limit: int,
    store: Chroma | None,
) -> list[tuple[Document, float]]:
    """Query either provided store, active sub-databases, or fallback store.

    Raises PipelineStageError immediately on fatal vector/embedding errors
    (e.g., dimension mismatch, invalid API key) without mindless retries.

    Args:
        clean_query: Stripped question string.
        limit: Candidate retrieval limit per store.
        store: Optional explicitly provided Chroma store instance.

    Returns:
        Aggregated list of (Document, score) tuples sorted by score descending.

    Raises:
        PipelineStageError: When ChromaDB or embedding lookup fails fatally.
    """
    try:
        if store is not None:
            return store.similarity_search_with_relevance_scores(clean_query, k=limit)

        root = Path(settings.chroma_persist_dir)
        sub_dbs = _get_sub_database_paths(root)
        if sub_dbs:
            aggregated: list[tuple[Document, float]] = []
            for sub_db in sub_dbs:
                sub_store = get_vector_store(persist_dir=str(sub_db), collection_name=sub_db.name)
                aggregated.extend(
                    sub_store.similarity_search_with_relevance_scores(clean_query, k=limit)
                )
            aggregated.sort(key=lambda item: item[1], reverse=True)
            return aggregated

        default_store = get_vector_store()
        return default_store.similarity_search_with_relevance_scores(clean_query, k=limit)
    except PipelineStageError:
        raise
    except Exception as exc:
        remediation = classify_error_remediation(exc)
        logger.error(f"[Stage: Vector Retrieval] Search failed: {exc}")
        raise PipelineStageError("Vector Retrieval (ChromaDB)", str(exc), remediation) from exc


@traceable(
    name="2.1b Lexical Retrieval (BM25)",
    run_type=RUN_TYPE_RETRIEVER,
    tags=[TAG_EKIP, TAG_RETRIEVER, "bm25"],
    metadata={META_MODULE: "app.retrieval.retriever", "step": "2.1b_bm25"},
)
def _query_bm25_candidates(clean_query: str, limit: int) -> list[tuple[Document, float]]:
    """Query per-archive BM25 indexes across all active sub-databases.

    Lazily backfills `bm25_index.json` from ChromaDB if an archive exists without one.

    Args:
        clean_query: Stripped user query string.
        limit: Candidate retrieval limit per archive.

    Returns:
        Aggregated list of (Document, bm25_score) sorted descending by score.
    """
    root = Path(settings.chroma_persist_dir)
    sub_dbs = _get_sub_database_paths(root)
    target_dirs = sub_dbs if sub_dbs else ([root] if root.exists() else [])

    aggregated: list[tuple[Document, float]] = []
    for directory in target_dirs:
        bm25_path = directory / BM25_INDEX_FILENAME
        if bm25_path.exists():
            bm25_store = BM25IndexStore.load(directory)
        elif (directory / CHROMA_SQLITE_FILE).exists():
            col_name = directory.name if sub_dbs else settings.chroma_collection_name
            chroma_store = get_vector_store(persist_dir=str(directory), collection_name=col_name)
            bm25_store = backfill_bm25_from_chroma(chroma_store, directory)
        else:
            continue

        aggregated.extend(bm25_store.search(clean_query, k=limit))

    aggregated.sort(key=lambda item: item[1], reverse=True)
    return aggregated[:limit]


def _filter_vector_only(
    candidates: list[tuple[Document, float]],
    threshold: float,
    limit: int,
) -> list[Document]:
    """Filter vector candidates by score threshold and enrich metadata.

    Args:
        candidates: Ranked (Document, score) pairs from ChromaDB.
        threshold: Minimum vector similarity score.
        limit: Maximum chunks to keep.

    Returns:
        Filtered Document chunks with `score` and `retrieval_method` set.
    """
    filtered: list[Document] = []
    for doc, score in candidates:
        if score >= threshold:
            meta = dict(doc.metadata)
            meta["score"] = round(float(score), 4)
            meta["vector_score"] = round(float(score), 4)
            meta["retrieval_method"] = METHOD_VECTOR
            filtered.append(Document(page_content=doc.page_content, metadata=meta))
        if len(filtered) >= limit:
            break
    return filtered


def _execute_production_retrieval(
    clean_query: str,
    limit: int,
    threshold: float,
    hybrid_on: bool,
    rerank_on: bool,
    reranker: BaseReranker | None,
) -> tuple[list[Document], dict[str, int]]:
    """Run 3-stage Hybrid (Vector + BM25 RRF) + Cross-Encoder Reranking pipeline.

    Args:
        clean_query: Stripped search query.
        limit: Final top_k chunk limit.
        threshold: Minimum vector score threshold when reranker is off.
        hybrid_on: Whether BM25 + Vector RRF fusion is active.
        rerank_on: Whether cross-encoder reranking is active.
        reranker: Optional explicit BaseReranker instance.

    Returns:
        Tuple of (final_documents, diagnostic_counts_dict).
    """
    multiplier = max(1, settings.retrieval_candidate_multiplier)
    candidate_k = max(limit * multiplier, MIN_CANDIDATE_POOL) if (hybrid_on or rerank_on) else limit
    vec_floor = min(threshold, settings.retrieval_vector_floor) if rerank_on else threshold

    raw_vector = _query_candidates(clean_query, candidate_k, store=None)
    vector_hits = [(doc, score) for doc, score in raw_vector if score >= vec_floor]

    bm25_hits = _query_bm25_candidates(clean_query, candidate_k) if hybrid_on else []

    if hybrid_on and bm25_hits:
        candidates = reciprocal_rank_fusion(vector_hits, bm25_hits, top_n=candidate_k)
    else:
        candidates = _filter_vector_only(vector_hits, vec_floor, candidate_k)

    if not candidates:
        stats = {"vector_hits": 0, "bm25_hits": 0, "fused_count": 0}
        return [], stats

    if rerank_on:
        final_chunks = rerank_documents(
            clean_query,
            candidates,
            top_k=limit,
            reranker=reranker,
        )
    else:
        final_chunks = candidates[:limit]

    stats = {
        "vector_hits": len(vector_hits),
        "bm25_hits": len(bm25_hits),
        "fused_count": len(candidates),
    }
    return final_chunks, stats


@traceable(
    name="2.1 Document Retrieval (Production RAG)",
    run_type=RUN_TYPE_RETRIEVER,
    tags=[TAG_EKIP, TAG_RETRIEVER],
    metadata={
        META_MODULE: "app.retrieval.retriever",
        META_LAYER: "retrieval",
        "step": "2.1_retrieval",
    },
)
def retrieve_chunks(
    query: str,
    top_k: int | None = None,
    min_score: float | None = None,
    store: Chroma | None = None,
    use_hybrid: bool | None = None,
    use_reranker: bool | None = None,
    reranker: BaseReranker | None = None,
) -> list[Document]:
    """Retrieve relevant chunks via Hybrid Search (BM25 + Vector RRF) and Reranking.

    When an explicit `store` is injected without `use_hybrid`/`use_reranker` overrides,
    preserves direct single-store vector retrieval for deterministic unit tests.

    Args:
        query: User's question or search query.
        top_k: Final number of chunks to return. Defaults to config value.
        min_score: Minimum similarity score threshold (0.0 to 1.0). Defaults to config.
        store: Optional Chroma vector store instance override.
        use_hybrid: Optional override to enable/disable BM25+Vector hybrid search.
        use_reranker: Optional override to enable/disable cross-encoder reranking.
        reranker: Optional explicit BaseReranker instance.

    Returns:
        List of ranked Document objects passing relevance thresholds.
    """
    clean_query = query.strip()
    if not clean_query:
        return []

    limit = top_k if top_k is not None else settings.retrieval_top_k
    threshold = min_score if min_score is not None else settings.retrieval_min_score

    if store is not None and use_hybrid is None and use_reranker is None:
        raw_candidates = _query_candidates(clean_query, limit, store)
        filtered = _filter_vector_only(raw_candidates, threshold, limit)
        add_trace_tags([f"chunks_found:{len(filtered)}", "mode:direct_vector"])
        add_trace_metadata({META_CHUNKS_COUNT: len(filtered), "top_k": limit})
        return filtered

    hybrid_on = settings.enable_hybrid_search if use_hybrid is None else use_hybrid
    rerank_default = (
        settings.enable_reranker and settings.reranker_backend != RerankerBackend.NONE
    )
    rerank_on = rerank_default if use_reranker is None else use_reranker

    final_chunks, stats = _execute_production_retrieval(
        clean_query, limit, threshold, hybrid_on, rerank_on, reranker
    )

    add_trace_tags(
        [
            f"chunks_found:{len(final_chunks)}",
            f"hybrid:{hybrid_on}",
            f"rerank:{rerank_on}",
        ]
    )
    add_trace_metadata(
        {
            META_CHUNKS_COUNT: len(final_chunks),
            **stats,
            "min_score": threshold,
            "top_k": limit,
            "sources": list({c.metadata.get("source", "") for c in final_chunks}),
        }
    )
    return final_chunks
