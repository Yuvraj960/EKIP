"""app.api.routes — FastAPI endpoints for knowledge querying and document ingestion.

Endpoints:
    GET  /health   Health check and version info
    POST /ask      Ask a question answered from indexed engineering documents
    POST /ingest   Trigger ingestion pipeline on a document directory

Usage:
    uvicorn app.api.routes:app --reload --port 8000
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException, status

from app.api.schemas import (
    AnswerResponse,
    AskRequest,
    CreateSessionRequest,
    CreateSessionResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    SessionListResponse,
    SessionSummary,
)
from app.history.models import ChatMessageRecord
from app.history.storage import (
    create_session,
    delete_session,
    get_session_messages,
    list_sessions,
)
from app.ingestion.run_ingest import run_ingestion_pipeline
from app.services.orchestrator import handle_query

APP_TITLE: str = "EKIP API"
APP_VERSION: str = "0.1.0"
HEALTHY_STATUS: str = "healthy"

app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    description="Engineering Knowledge Intelligence Platform REST API.",
)


@app.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Health Check",
)
def health_check() -> HealthResponse:
    """Return system operational status and application version.

    Returns:
        HealthResponse object.
    """
    return HealthResponse(status=HEALTHY_STATUS, version=APP_VERSION)


@app.post(
    "/ask",
    response_model=AnswerResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask Question",
)
def ask(request: AskRequest) -> AnswerResponse:
    """Answer an engineering question using RAG retrieval and citations.

    Args:
        request: AskRequest containing question text, optional top_k, and session_id.

    Returns:
        AnswerResponse with synthesized answer, citations, and evidence status.
    """
    return handle_query(
        request.question,
        top_k=request.top_k,
        session_id=request.session_id,
    )


@app.get(
    "/sessions",
    response_model=SessionListResponse,
    status_code=status.HTTP_200_OK,
    summary="List Chat Sessions",
)
def get_chat_sessions() -> SessionListResponse:
    """Retrieve all saved conversational threads.

    Returns:
        SessionListResponse containing session summaries and total count.
    """
    records = list_sessions()
    summaries = [
        SessionSummary(
            id=r.id,
            title=r.title,
            created_at=r.created_at,
            updated_at=r.updated_at,
            message_count=r.message_count,
        )
        for r in records
    ]
    return SessionListResponse(sessions=summaries, total=len(summaries))


@app.post(
    "/sessions",
    response_model=CreateSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create Chat Session",
)
def create_chat_session(payload: CreateSessionRequest) -> CreateSessionResponse:
    """Initiate a new conversation thread.

    Args:
        payload: Optional session title.

    Returns:
        CreateSessionResponse with session_id and assigned title.
    """
    sid = create_session(title=payload.title)
    return CreateSessionResponse(session_id=sid, title=payload.title or "New Conversation")


@app.get(
    "/sessions/{session_id}/messages",
    response_model=list[ChatMessageRecord],
    status_code=status.HTTP_200_OK,
    summary="Get Session Messages",
)
def get_messages_for_session(session_id: str) -> list[ChatMessageRecord]:
    """Retrieve dialogue turns for a specific chat session.

    Args:
        session_id: Unique session identifier.

    Returns:
        List of ChatMessageRecord objects.
    """
    return get_session_messages(session_id)


@app.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete Chat Session",
)
def remove_chat_session(session_id: str) -> dict[str, str]:
    """Remove a conversational thread and its message records.

    Args:
        session_id: Unique session identifier.

    Returns:
        Status confirmation dictionary.

    Raises:
        HTTPException: If session is not found.
    """
    deleted = delete_session(session_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session not found: '{session_id}'",
        )
    return {"status": "DELETED", "session_id": session_id}


@app.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
    summary="Ingest Documents",
)
def ingest_documents(request: IngestRequest) -> IngestResponse:
    """Execute document ingestion and indexing for a directory.

    Args:
        request: IngestRequest specifying folder path.

    Returns:
        IngestResponse with count of loaded documents and indexed chunks.

    Raises:
        HTTPException: If target folder does not exist.
    """
    target_path = Path(request.folder_path)
    if not target_path.is_dir():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Directory not found: '{request.folder_path}'",
        )

    doc_count, chunk_count = run_ingestion_pipeline(target_path)
    return IngestResponse(
        documents_loaded=doc_count,
        chunks_indexed=chunk_count,
        status="SUCCESS",
    )
