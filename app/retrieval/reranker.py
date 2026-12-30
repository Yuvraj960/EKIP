"""app.retrieval.reranker — Second-stage Cross-Encoder Reranking subsystem.

Jointly scores (query, passage) pairs using a lightweight local ONNX
cross-encoder (FlashRank) running on CPU with zero GPU VRAM footprint, or an
optional PyTorch sentence-transformers CrossEncoder backend.

Usage:
    from app.retrieval.reranker import rerank_documents
    top_chunks = rerank_documents("JWT expiry timeout", fused_chunks, top_k=5)
"""

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langsmith import traceable

from app.core.config import RerankerBackend, settings
from app.core.errors import classify_error_remediation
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

logger = get_logger(__name__)

# Process-level lazy caches keyed by (model_name, cache_dir)
_FLASHRANK_CACHE: dict[tuple[str, str], Any] = {}
_CROSS_ENCODER_CACHE: dict[str, Any] = {}


def clear_reranker_cache() -> None:
    """Clear cached reranker model instances (used in testing)."""
    _FLASHRANK_CACHE.clear()
    _CROSS_ENCODER_CACHE.clear()


def _sigmoid(value: float) -> float:
    """Compute numerically stable logistic sigmoid mapping logits to (0.0, 1.0).

    Args:
        value: Raw logit score.

    Returns:
        Probability value in (0.0, 1.0).
    """
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_v = math.exp(value)
    return exp_v / (1.0 + exp_v)


class BaseReranker(ABC):
    """Abstract base interface for second-stage passage rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int,
    ) -> list[Document]:
        """Score and re-order candidate documents against the user query.

        Args:
            query: User search query string.
            documents: Candidate LangChain Document chunks from Stage 1.
            top_k: Maximum number of reranked documents to return.

        Returns:
            Re-ordered list of Documents with `rerank_score` metadata attached.
        """


class NoOpReranker(BaseReranker):
    """Passthrough reranker used when reranking is disabled."""

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int,
    ) -> list[Document]:
        """Return candidate documents unchanged up to top_k."""
        return documents[:top_k]


class FlashRankReranker(BaseReranker):
    """Lightweight ONNX CPU Cross-Encoder reranker powered by FlashRank.

    Attributes:
        model_name: Quantized ONNX model identifier (e.g. 'ms-marco-MiniLM-L-12-v2').
        cache_dir: Directory where ONNX weights are cached on disk.
    """

    def __init__(
        self,
        model_name: str | None = None,
        cache_dir: str | None = None,
    ) -> None:
        """Initialize FlashRankReranker configuration.

        Args:
            model_name: Optional ONNX model name override.
            cache_dir: Optional local cache directory override.
        """
        self.model_name = model_name or settings.reranker_model
        self.cache_dir = cache_dir or settings.reranker_cache_dir

    def _get_ranker(self) -> Any:
        """Lazily load and cache the FlashRank ONNX Ranker instance."""
        cache_key = (self.model_name, self.cache_dir)
        if cache_key not in _FLASHRANK_CACHE:
            from flashrank import Ranker

            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
            _FLASHRANK_CACHE[cache_key] = Ranker(
                model_name=self.model_name,
                cache_dir=self.cache_dir,
            )
        return _FLASHRANK_CACHE[cache_key]

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int,
    ) -> list[Document]:
        """Execute FlashRank ONNX cross-encoder inference over candidate passages.

        Args:
            query: User query string.
            documents: Candidate documents from Stage 1 retrieval.
            top_k: Maximum number of reranked documents to return.

        Returns:
            Documents sorted descending by calibrated ONNX cross-encoder score.
        """
        if not documents or top_k <= 0:
            return []

        from flashrank import RerankRequest

        ranker = self._get_ranker()
        passages = [
            {"id": idx, "text": doc.page_content}
            for idx, doc in enumerate(documents)
        ]
        request = RerankRequest(query=query, passages=passages)
        ranked = ranker.rerank(request)

        results: list[Document] = []
        for item in ranked[:top_k]:
            orig_idx = int(item["id"])
            raw_score = float(item["score"])
            orig_doc = documents[orig_idx]
            meta = dict(orig_doc.metadata)
            meta["rerank_score"] = round(raw_score, 4)
            meta["score"] = round(raw_score, 4)
            results.append(Document(page_content=orig_doc.page_content, metadata=meta))
        return results


class CrossEncoderReranker(BaseReranker):
    """Optional PyTorch sentence-transformers CrossEncoder backend."""

    def __init__(self, model_name: str | None = None) -> None:
        """Initialize CrossEncoderReranker configuration.

        Args:
            model_name: HuggingFace CrossEncoder model identifier.
        """
        self.model_name = model_name or settings.reranker_model

    def _get_model(self) -> Any:
        """Lazily import and cache sentence-transformers CrossEncoder."""
        if self.model_name not in _CROSS_ENCODER_CACHE:
            from sentence_transformers import CrossEncoder

            _CROSS_ENCODER_CACHE[self.model_name] = CrossEncoder(self.model_name)
        return _CROSS_ENCODER_CACHE[self.model_name]

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int,
    ) -> list[Document]:
        """Score (query, passage) pairs with PyTorch CrossEncoder and calibrate scores.

        Args:
            query: User query string.
            documents: Candidate documents from Stage 1 retrieval.
            top_k: Maximum number of reranked documents to return.

        Returns:
            Documents sorted descending by normalized [0, 1] relevance score.
        """
        if not documents or top_k <= 0:
            return []

        model = self._get_model()
        pairs = [(query, doc.page_content) for doc in documents]
        raw_scores = [float(s) for s in model.predict(pairs)]

        needs_sigmoid = any(s < 0.0 or s > 1.0 for s in raw_scores)
        scored_docs: list[tuple[Document, float]] = []
        for doc, raw in zip(documents, raw_scores, strict=False):
            calibrated = _sigmoid(raw) if needs_sigmoid else raw
            meta = dict(doc.metadata)
            meta["rerank_score"] = round(calibrated, 4)
            meta["score"] = round(calibrated, 4)
            scored_docs.append((Document(page_content=doc.page_content, metadata=meta), calibrated))

        scored_docs.sort(key=lambda item: item[1], reverse=True)
        return [doc for doc, _ in scored_docs[:top_k]]


def get_reranker(backend: RerankerBackend | None = None) -> BaseReranker:
    """Factory returning the configured second-stage reranker instance.

    Args:
        backend: Optional RerankerBackend override. Defaults to settings.reranker_backend.

    Returns:
        Configured BaseReranker implementation.
    """
    if not settings.enable_reranker and backend is None:
        return NoOpReranker()

    active_backend = backend or settings.reranker_backend
    if active_backend == RerankerBackend.FLASHRANK:
        return FlashRankReranker()
    if active_backend == RerankerBackend.CROSS_ENCODER:
        return CrossEncoderReranker()
    return NoOpReranker()


@traceable(
    name="2.1d Cross-Encoder Reranking",
    run_type=RUN_TYPE_RETRIEVER,
    tags=[TAG_EKIP, TAG_RETRIEVER, "reranker"],
    metadata={
        META_MODULE: "app.retrieval.reranker",
        META_LAYER: "retrieval",
        "step": "2.1d_rerank",
    },
)
def rerank_documents(
    query: str,
    documents: list[Document],
    top_k: int,
    min_score: float | None = None,
    reranker: BaseReranker | None = None,
) -> list[Document]:
    """Rerank Stage-1 candidates with a cross-encoder and apply relevance thresholding.

    Fails fast on runtime errors (zero mindless retries), logging a structured
    stage diagnostic and cleanly falling back to Stage-1 RRF order.

    Args:
        query: Clean user search query.
        documents: Fused candidate documents from Stage 1.
        top_k: Final maximum chunk count to return.
        min_score: Minimum calibrated reranker relevance score. Defaults to config.
        reranker: Optional explicit BaseReranker instance for testing/DI.

    Returns:
        Top-K reranked documents exceeding min_score.
    """
    if not documents or top_k <= 0:
        return []

    threshold = min_score if min_score is not None else settings.reranker_min_score
    active_reranker = reranker if reranker is not None else get_reranker()

    if isinstance(active_reranker, NoOpReranker):
        return documents[:top_k]

    try:
        scored = active_reranker.rerank(query, documents, top_k=len(documents))
    except Exception as exc:
        remediation = classify_error_remediation(exc)
        logger.warning(
            f"[Stage: Cross-Encoder Reranking] Reranker failed ({exc}); "
            f"falling back to Stage-1 RRF ranking without retrying. {remediation}"
        )
        add_trace_tags(["rerank_fallback:true"])
        add_trace_metadata({"rerank_error": str(exc), "rerank_fallback": True})
        return documents[:top_k]

    filtered = [
        doc for doc in scored if float(doc.metadata.get("rerank_score", 0.0)) >= threshold
    ][:top_k]

    add_trace_tags([f"reranked_kept:{len(filtered)}"])
    add_trace_metadata(
        {
            META_CHUNKS_COUNT: len(filtered),
            "candidates_in": len(documents),
            "reranker_min_score": threshold,
            "reranker_model": settings.reranker_model,
            "rerank_fallback": False,
        }
    )
    return filtered
