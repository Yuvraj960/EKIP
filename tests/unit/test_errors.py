"""tests.unit.test_errors — Unit tests for fail-fast stage diagnostics in app.core.errors."""

from app.core.errors import (
    PipelineStageError,
    classify_error_remediation,
    format_pipeline_fallback,
)


def test_classify_error_remediation_dimension_mismatch() -> None:
    """Verify embedding dimension mismatch provides explicit reset guidance."""
    hint = classify_error_remediation(
        ValueError("Collection expecting embedding with dimension of 768, got 3072")
    )
    assert "dimension mismatch" in hint.lower()
    assert "ekip reset" in hint


def test_classify_error_remediation_quota_and_api_key() -> None:
    """Verify API key and quota errors return targeted troubleshooting hints."""
    key_hint = classify_error_remediation(RuntimeError("401 Invalid API_KEY"))
    quota_hint = classify_error_remediation(RuntimeError("429 RESOURCE_EXHAUSTED quota"))
    assert "GEMINI_API_KEY" in key_hint
    assert "DOCUMENT_AWARE" in quota_hint


def test_format_pipeline_fallback_contains_stage_and_fix() -> None:
    """Verify fallback message cleanly names the failing stage and suggested fix."""
    exc = PipelineStageError(
        stage="Vector Retrieval (ChromaDB)",
        detail="Invalid dimension",
        remediation="Run ekip reset --force",
    )
    msg = format_pipeline_fallback("Vector Retrieval (ChromaDB)", exc)
    assert "Vector Retrieval (ChromaDB)" in msg
    assert "Suggested Fix" in msg
    assert "without" in msg.lower() or "avoid repeated failed retries" in msg.lower()
