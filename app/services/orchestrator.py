"""app.services.orchestrator — Central request orchestrator and router.

Routes incoming user queries to the RAG answer pipeline or the bounded
action agent based on query classification.

Usage:
    from app.services.orchestrator import handle_query
    response = handle_query("Where is OAuth documented?")
"""

from typing import Any

from langsmith import traceable

from app.agents.agent import run_agent
from app.api.schemas import AnswerResponse, EvidenceStatus, QueryType
from app.chains.answer import answer_question
from app.chains.classify import classify_query
from app.chains.condense import condense_query
from app.core.config import settings
from app.core.errors import PipelineStageError, format_pipeline_fallback
from app.core.logging import get_logger
from app.core.tracing import (
    META_CITATIONS_COUNT,
    META_EVIDENCE_STATUS,
    META_LAYER,
    META_MODULE,
    META_QUERY_TYPE,
    RUN_TYPE_CHAIN,
    TAG_EKIP,
    TAG_ORCHESTRATOR,
    add_trace_metadata,
    add_trace_tags,
    set_trace_name,
)
from app.history.models import ChatMessageRecord
from app.history.storage import add_chat_message, get_session_messages
from app.retrieval.context import extract_citations
from app.retrieval.retriever import retrieve_chunks

logger = get_logger(__name__)

AGENT_CONFIDENCE_NOTE: str = (
    "This is a draft produced by the agent. Please review before use."
)
NO_ACTION_EVIDENCE_ANSWER: str = (
    "I do not have enough relevant engineering runbook documentation "
    "in the indexed corpus to perform this action or draft this checklist."
)
NO_ACTION_EVIDENCE_NOTE: str = (
    "Action rejected: No supporting documentation found in the indexed corpus."
)
REFUSAL_PHRASES: tuple[str, ...] = (
    "do not have access",
    "no relevant runbook",
    "not found",
    "cannot find",
    "insufficient",
    "apologize",
    "not have documented",
)


def _handle_action_request(
    clean_query: str,
    top_k: int | None = None,
    history: list[ChatMessageRecord] | None = None,
    retrieval_query: str | None = None,
) -> AnswerResponse:
    """Execute bounded agent action with pre-flight relevance check and evidence grading.

    Args:
        clean_query: Cleaned user action request query.
        top_k: Optional chunk count limit.
        history: Optional list of recent dialogue turn records.
        retrieval_query: Optional condensed search query for runbook retrieval.

    Returns:
        AnswerResponse with agent output, citations, and validated evidence status.
    """
    search_query = retrieval_query or clean_query
    try:
        supporting_chunks = retrieve_chunks(search_query, top_k=top_k or 3)
    except PipelineStageError as exc:
        return AnswerResponse(
            answer=format_pipeline_fallback(exc.stage, exc),
            citations=[],
            evidence_status=EvidenceStatus.INSUFFICIENT,
            confidence_note=f"Action pre-flight halted at stage '{exc.stage}'.",
        )
    except Exception as exc:
        return AnswerResponse(
            answer=format_pipeline_fallback("Action Pre-Flight Retrieval", exc),
            citations=[],
            evidence_status=EvidenceStatus.INSUFFICIENT,
            confidence_note="Action pre-flight retrieval encountered an unexpected error.",
        )

    if not supporting_chunks:
        return AnswerResponse(
            answer=NO_ACTION_EVIDENCE_ANSWER,
            citations=[],
            evidence_status=EvidenceStatus.INSUFFICIENT,
            confidence_note=NO_ACTION_EVIDENCE_NOTE,
        )

    try:
        agent_output = (
            run_agent(clean_query, history=history) if history else run_agent(clean_query)
        )
    except Exception as exc:
        logger.error(f"[Stage: Bounded Agent] Execution failed: {exc}")
        return AnswerResponse(
            answer=format_pipeline_fallback("Bounded Action Agent", exc),
            citations=[],
            evidence_status=EvidenceStatus.INSUFFICIENT,
            confidence_note="Bounded agent halted without retrying.",
        )
    output_lower = agent_output.lower()
    is_missing = any(phrase in output_lower for phrase in REFUSAL_PHRASES)

    if is_missing:
        return AnswerResponse(
            answer=agent_output,
            citations=[],
            evidence_status=EvidenceStatus.INSUFFICIENT,
            confidence_note=AGENT_CONFIDENCE_NOTE,
        )

    citations = extract_citations(supporting_chunks)
    return AnswerResponse(
        answer=agent_output,
        citations=citations,
        evidence_status=EvidenceStatus.SUFFICIENT,
        confidence_note=AGENT_CONFIDENCE_NOTE,
    )


def _persist_session_turn(
    session_id: str,
    user_query: str,
    response: AnswerResponse,
) -> None:
    """Save user question and assistant answer record into SQLite chat database.

    Args:
        session_id: Active session identifier.
        user_query: Sanitized user query text.
        response: Synthesized AnswerResponse payload.
    """
    add_chat_message(session_id, role="user", content=user_query)
    cit_payloads = [c.model_dump() for c in response.citations]
    add_chat_message(
        session_id,
        role="assistant",
        content=response.answer,
        evidence_status=response.evidence_status.value,
        citations=cit_payloads,
        confidence_note=response.confidence_note,
    )


@traceable(
    name="EKIP Query Execution",
    run_type=RUN_TYPE_CHAIN,
    tags=[TAG_EKIP, TAG_ORCHESTRATOR],
    metadata={META_MODULE: "app.services.orchestrator", META_LAYER: "orchestrator"},
)
def handle_query(
    query: str,
    top_k: int | None = None,
    session_id: str | None = None,
) -> AnswerResponse:
    """Route a user query to RAG answer generation or the bounded agent.

    Args:
        query: User's question or command string.
        top_k: Optional maximum count of chunks to retrieve for context.
        session_id: Optional persistent chat session identifier.

    Returns:
        AnswerResponse with synthesized answer, citations, and evidence status.
    """
    clean_query = query.strip()
    set_trace_name(f"EKIP Query: {clean_query[:45]}")
    add_trace_metadata({"user_query": clean_query, "session_id": session_id or "none"})

    history: list[ChatMessageRecord] = []
    if session_id:
        history = get_session_messages(session_id, limit=settings.chat_history_max_turns * 2)

    search_query = condense_query(clean_query, history) if history else clean_query
    try:
        query_type = classify_query(search_query)
    except Exception as exc:
        logger.error(f"[Stage: Query Classification] Failed: {exc}")
        return AnswerResponse(
            answer=format_pipeline_fallback("Query Classification", exc),
            citations=[],
            evidence_status=EvidenceStatus.INSUFFICIENT,
            confidence_note="Orchestrator halted at query classification stage.",
        )
    add_trace_tags([f"query_type:{query_type.value}"])
    add_trace_metadata({META_QUERY_TYPE: query_type.value})

    kwargs: dict[str, Any] = {"top_k": top_k}
    if history:
        kwargs["history"] = history
    if search_query != clean_query:
        kwargs["retrieval_query"] = search_query

    if query_type == QueryType.ACTION_REQUEST:
        resp = _handle_action_request(clean_query, **kwargs)
    else:
        resp = answer_question(clean_query, **kwargs)

    if session_id:
        _persist_session_turn(session_id, clean_query, resp)

    add_trace_tags([f"evidence:{resp.evidence_status.value}"])
    add_trace_metadata(
        {
            META_EVIDENCE_STATUS: resp.evidence_status.value,
            META_CITATIONS_COUNT: len(resp.citations),
        }
    )
    return resp
