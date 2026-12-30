"""tests.unit.test_semantic_chunker — Unit tests for app.ingestion.semantic_chunker."""

from unittest.mock import MagicMock

from app.ingestion.semantic_chunker import (
    _compute_percentile,
    _cosine_distance,
    semantic_split_text,
    split_into_sentences,
)


def test_split_into_sentences_preserves_versions_and_abbreviations() -> None:
    """Verify abbreviations (e.g.) and version strings (v2.4.1) do not break sentences."""
    text = (
        "Deploy release v2.4.1 to staging (e.g. us-east-1 cluster). "
        "Verify health endpoints on 127.0.0.1 immediately! "
        "Rollback triggers if error rate exceeds 1.5%."
    )
    sentences = split_into_sentences(text)
    assert len(sentences) == 3
    assert "v2.4.1" in sentences[0]
    assert "e.g." in sentences[0]
    assert "127.0.0.1" in sentences[1]


def test_cosine_distance_identical_and_orthogonal_vectors() -> None:
    """Verify cosine distance equals 0.0 for identical vectors and 1.0 for orthogonal."""
    assert _cosine_distance([1.0, 0.0], [1.0, 0.0]) == 0.0
    assert _cosine_distance([1.0, 0.0], [0.0, 1.0]) == 1.0
    assert _cosine_distance([0.0, 0.0], [1.0, 0.0]) == 1.0


def test_compute_percentile_interpolation() -> None:
    """Verify linear-interpolated percentile calculations."""
    assert _compute_percentile([0.1, 0.2, 0.3, 0.4, 0.5], 50.0) == 0.3
    assert _compute_percentile([0.1, 0.2, 0.3, 0.4, 0.5], 100.0) == 0.5
    assert _compute_percentile([], 90.0) == 0.0


def test_semantic_split_text_detects_topic_shift() -> None:
    """Verify semantic splitter breaks cleanly where synthetic vectors shift topics."""
    text = (
        "OAuth2 tokens expire after 60 minutes in production. "
        "Refresh tokens rotate automatically on every call. "
        "Kubernetes HPA scales pods when CPU exceeds 70 percent. "
        "Canary rollouts hold at 10 percent traffic for 15 minutes."
    )
    mock_emb = MagicMock()
    # First two sentences share topic A [1, 0]; last two share topic B [0, 1]
    mock_emb.embed_documents.return_value = [
        [1.0, 0.0],
        [0.98, 0.02],
        [0.02, 0.98],
        [0.0, 1.0],
    ]

    chunks = semantic_split_text(
        text,
        embeddings=mock_emb,
        max_chunk_size=180,
        min_chunk_size=40,
        percentile_threshold=80.0,
    )
    assert len(chunks) == 2
    assert "OAuth2" in chunks[0]
    assert "Kubernetes" in chunks[1]
    mock_emb.embed_documents.assert_called_once()


def test_semantic_split_text_short_text_skips_embeddings() -> None:
    """Verify text already under max_chunk_size returns directly without embedding calls."""
    mock_emb = MagicMock()
    chunks = semantic_split_text("Short technical note.", embeddings=mock_emb, max_chunk_size=500)
    assert chunks == ["Short technical note."]
    mock_emb.embed_documents.assert_not_called()
