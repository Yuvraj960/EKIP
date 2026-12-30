"""tests.unit.test_hybrid_retriever — Unit tests for app.retrieval.hybrid (RRF)."""

from langchain_core.documents import Document

from app.retrieval.hybrid import (
    METHOD_BM25,
    METHOD_HYBRID,
    METHOD_VECTOR,
    reciprocal_rank_fusion,
)


def test_rrf_prioritizes_chunks_found_in_both_modalities() -> None:
    """Verify documents matched by both Vector and BM25 outrank single-modality hits."""
    doc_both = Document(
        page_content="JWT_EXPIRY_SEC defaults to 3600 seconds.",
        metadata={"source": "auth.md", "chunk_id": "auth_001"},
    )
    doc_vec_only = Document(
        page_content="Authentication uses OAuth2 bearer tokens.",
        metadata={"source": "auth.md", "chunk_id": "auth_002"},
    )
    doc_bm25_only = Document(
        page_content="Legacy config key JWT_EXPIRY_SEC note.",
        metadata={"source": "legacy.md", "chunk_id": "legacy_001"},
    )

    vector_hits = [(doc_vec_only, 0.90), (doc_both, 0.85)]
    bm25_hits = [(doc_bm25_only, 9.5), (doc_both, 8.2)]

    fused = reciprocal_rank_fusion(
        vector_hits,
        bm25_hits,
        vector_weight=0.6,
        bm25_weight=0.4,
        rrf_k=60,
        top_n=5,
    )

    assert len(fused) == 3
    assert fused[0].metadata["chunk_id"] == "auth_001"
    assert fused[0].metadata["retrieval_method"] == METHOD_HYBRID
    assert fused[0].metadata["vector_score"] == 0.85
    assert fused[0].metadata["bm25_score"] == 8.2
    assert fused[1].metadata["retrieval_method"] == METHOD_VECTOR
    assert fused[2].metadata["retrieval_method"] == METHOD_BM25


def test_rrf_preserves_multimodal_visual_metadata() -> None:
    """Verify visual artifact provenance (image_path, page_number) survives RRF fusion."""
    visual_doc = Document(
        page_content="[FLOWCHART] Service mesh ingress routing diagram",
        metadata={
            "source": "arch.pdf",
            "chunk_id": "arch_vis_2_001",
            "is_visual": True,
            "image_path": "/data/uploaded_docs/arch/images/p2_fig1.png",
            "page_number": 2,
            "element_type": "flowchart",
        },
    )
    fused = reciprocal_rank_fusion([(visual_doc, 0.88)], [(visual_doc, 6.4)], top_n=5)
    assert len(fused) == 1
    assert fused[0].metadata["is_visual"] is True
    assert fused[0].metadata["image_path"] == "/data/uploaded_docs/arch/images/p2_fig1.png"
    assert fused[0].metadata["page_number"] == 2
    assert fused[0].metadata["retrieval_method"] == METHOD_HYBRID
