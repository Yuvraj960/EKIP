"""app.core.errors — Custom exception classes for EKIP.

Using custom exceptions (instead of generic Exception) makes error handling
cleaner and lets the API return meaningful error messages.

Usage:
    from app.core.errors import DocumentNotFoundError, PermissionDeniedError
    raise DocumentNotFoundError(f"No document with id: {doc_id}")
"""


class EKIPError(Exception):
    """Base exception for all EKIP application errors."""


class DocumentNotFoundError(EKIPError):
    """Raised when a requested document is not in the index."""


class InsufficientEvidenceError(EKIPError):
    """Raised when retrieved chunks don't meet the minimum threshold."""


class PermissionDeniedError(PermissionError, EKIPError):
    """Raised when an agent tries to call a tool not in the allowlist."""


class IngestionError(EKIPError):
    """Raised when document ingestion fails."""


class ValidationError(EKIPError):
    """Raised when LLM output fails Pydantic validation."""


class PipelineStageError(EKIPError):
    """Raised when a specific RAG pipeline stage fails without retrying.

    Attributes:
        stage: Human-readable name of the failing pipeline stage.
        detail: Underlying error detail string.
        remediation: Actionable hint to help the operator resolve the issue.
    """

    def __init__(self, stage: str, detail: str, remediation: str = "") -> None:
        """Initialize a fail-fast stage error with diagnostic metadata.

        Args:
            stage: Name of the pipeline stage where failure occurred.
            detail: Concrete exception summary or failure cause.
            remediation: Optional actionable troubleshooting step.
        """
        self.stage = stage
        self.detail = detail
        self.remediation = remediation
        hint = f" Action: {remediation}" if remediation else ""
        super().__init__(f"[Stage: {stage}] {detail}{hint}")


def classify_error_remediation(exc: Exception) -> str:
    """Inspect an exception and return a concise, actionable remediation hint.

    Args:
        exc: Raised exception instance.

    Returns:
        Clear user-facing troubleshooting guidance tailored to the failure mode.
    """
    msg = str(exc).lower()
    if "dimension" in msg and ("expect" in msg or "match" in msg):
        return (
            "Embedding dimension mismatch detected (likely switching between Local and Hosted "
            "embedding models). Run `ekip reset --force` or click 'Clear Database & Reset' "
            "and re-index your documents."
        )
    if "api_key" in msg or "api key" in msg or "401" in msg or "403" in msg:
        return "Verify that `GEMINI_API_KEY` is correctly configured in your `.env` file."
    if "quota" in msg or "429" in msg or "resource_exhausted" in msg or "rate limit" in msg:
        return (
            "API rate limit or free-tier quota exceeded. Wait briefly, or set "
            "`CHUNKING_STRATEGY=DOCUMENT_AWARE` in `.env` to conserve embedding calls."
        )
    if "connection" in msg or "refused" in msg or "timed out" in msg:
        return "Check network connectivity or verify the configured model endpoint is reachable."
    return "Inspect application logs or LangSmith trace for the exact stack trace."


def format_pipeline_fallback(stage: str, exc: Exception) -> str:
    """Format a polished, non-retrying fallback message identifying the failing stage.

    Args:
        stage: Name of the RAG stage that encountered the failure.
        exc: Underlying exception instance.

    Returns:
        Structured diagnostic message suitable for UI and API responses.
    """
    error_type = type(exc).__name__
    detail = str(exc).strip() or error_type
    remediation = classify_error_remediation(exc)
    return (
        f"EKIP halted processing at stage **{stage}** to avoid repeated failed retries.\n\n"
        f"- **Error ({error_type})**: `{detail}`\n"
        f"- **Suggested Fix**: {remediation}"
    )
