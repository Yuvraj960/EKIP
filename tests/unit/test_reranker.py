"""tests.unit.test_reranker — Unit tests for app.retrieval.reranker."""

from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from app.retrieval.reranker import (
    BaseReranker,
    CrossEncoderReranker,
    FlashRankReranker,
    NoOpReranker,
    rerank_documents,
)


class _StubReranker(BaseReranker):
    """Deterministic stub reranker for isolated unit tests."""

    def __init__(self, scores: list[float]) -> None:
        self._scores = scores

    def rerank(self, query: str, documents: list[Document], top_k: int) -> list[Document]:
        pairs = []
        for doc, sc in zip(documents, self._scores, strict=False):
            meta = dict(doc.metadata)
            meta["rerank_score"] = sc
            meta["score"] = sc
            pairs.append((Document(page_content=doc.page_content, metadata=meta), sc))
        pairs.sort(key=lambda item: item[1], reverse=True)
        return [d for d, _ in pairs[:top_k]]


def test_rerank_documents_filters_below_threshold_and_sorts() -> None:
    """Verify reranker elevates best passage and drops low-scoring off-topic noise."""
    docs = [
        Document(page_content="Weak passage", metadata={"source": "a.md"}),
        Document(page_content="Exact match passage", metadata={"source": "b.md"}),
        Document(page_content="Unrelated recipe", metadata={"source": "c.md"}),
    ]
    stub = _StubReranker(scores=[0.42, 0.96, 0.02])

    results = rerank_documents("JWT expiry", docs, top_k=2, min_score=0.15, reranker=stub)
    assert len(results) == 2
    assert results[0].metadata["source"] == "b.md"
    assert results[0].metadata["rerank_score"] == 0.96
    assert results[1].metadata["source"] == "a.md"


def test_flashrank_reranker_maps_scores_and_preserves_metadata() -> None:
    """Verify FlashRankReranker maps ONNX output IDs back to original Document metadata."""
    docs = [
        Document(
            page_content="First doc",
            metadata={"source": "a.md", "retrieval_method": "hybrid", "page_number": 3},
        ),
        Document(
            page_content="Second doc",
            metadata={"source": "b.md", "retrieval_method": "bm25"},
        ),
    ]
    mock_ranker = MagicMock()
    mock_ranker.rerank.return_value = [
        {"id": 1, "text": "Second doc", "score": 0.91234},
        {"id": 0, "text": "First doc", "score": 0.65432},
    ]

    fr = FlashRankReranker(model_name="ms-marco-MiniLM-L-12-v2")
    with patch.object(fr, "_get_ranker", return_value=mock_ranker):
        ranked = fr.rerank("query", docs, top_k=2)

    assert len(ranked) == 2
    assert ranked[0].metadata["source"] == "b.md"
    assert ranked[0].metadata["rerank_score"] == 0.9123
    assert ranked[0].metadata["retrieval_method"] == "bm25"
    assert ranked[1].metadata["page_number"] == 3


def test_cross_encoder_reranker_applies_sigmoid_to_unbounded_logits() -> None:
    """Verify CrossEncoderReranker calibrates raw logits into (0, 1) probabilities."""
    docs = [
        Document(page_content="Bad match", metadata={"source": "bad.md"}),
        Document(page_content="Great match", metadata={"source": "good.md"}),
    ]
    mock_model = MagicMock()
    mock_model.predict.return_value = [-4.0, 5.0]

    ce = CrossEncoderReranker(model_name="cross-encoder/test")
    with patch.object(ce, "_get_model", return_value=mock_model):
        ranked = ce.rerank("query", docs, top_k=2)

    assert ranked[0].metadata["source"] == "good.md"
    assert 0.98 < ranked[0].metadata["rerank_score"] <= 1.0
    assert 0.0 <= ranked[1].metadata["rerank_score"] < 0.05


def test_reranker_fails_fast_and_falls_back_to_stage1_order() -> None:
    """Verify reranker exceptions do not retry or crash, returning Stage-1 order."""
    docs = [
        Document(page_content="Stage 1 top", metadata={"source": "top.md", "score": 0.8}),
        Document(page_content="Stage 1 second", metadata={"source": "sec.md", "score": 0.7}),
    ]
    broken = MagicMock(spec=BaseReranker)
    broken.rerank.side_effect = RuntimeError("ONNX model file missing")

    results = rerank_documents("query", docs, top_k=2, reranker=broken)
    assert len(results) == 2
    assert results[0].metadata["source"] == "top.md"
    assert broken.rerank.call_count == 1


def test_noop_reranker_returns_top_k_unchanged() -> None:
    """Verify NoOpReranker passes through Stage-1 documents up to top_k."""
    docs = [Document(page_content=f"Doc {i}", metadata={}) for i in range(4)]
    results = rerank_documents("q", docs, top_k=2, reranker=NoOpReranker())
    assert len(results) == 2
    assert results[0].page_content == "Doc 0"
