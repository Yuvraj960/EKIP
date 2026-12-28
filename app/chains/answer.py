"""app.chains.answer — RAG answer generation chain.

Composes chunk retrieval, context formatting, prompting, LLM invocation,
and Pydantic response validation into an LCEL pipeline.

Usage:
    from app.chains.answer import answer_question
    response = answer_question("What is the deployment procedure?")
"""

from typing import Any

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable

from app.api.schemas import AnswerResponse, Citation, EvidenceStatus
from app.core.errors import PipelineStageError, format_pipeline_fallback
from app.core.llm import get_chat_llm
from app.core.logging import get_logger
from app.core.tracing import (
    META_CITATIONS_COUNT,
    META_EVIDENCE_STATUS,
    META_LAYER,
    META_MODULE,
    RUN_TYPE_CHAIN,
    RUN_TYPE_LLM,
    TAG_EKIP,
    TAG_RAG,
    add_trace_metadata,
    add_trace_tags,
)
from app.history.models import ChatMessageRecord
from app.history.storage import format_history_for_llm
from app.retrieval.context import extract_citations, format_context
from app.retrieval.retriever import retrieve_chunks

logger = get_logger(__name__)

RAG_SYSTEM_PROMPT: str = (
    "You are an AI assistant for the Engineering Knowledge Intelligence Platform (EKIP).\n"
    "Answer developer questions using ONLY the provided documentation evidence.\n\n"
    "Rules:\n"
    "1. Rely exclusively on the evidence provided in the user prompt.\n"
    "2. If evidence does not contain sufficient information, set evidence_status to "
    "'INSUFFICIENT' and state that the information was not found.\n"
    "3. If evidence only partially addresses the question, set evidence_status to 'PARTIAL' "
    "and explain missing aspects in confidence_note.\n"
    "4. If evidence fully answers the question, set evidence_status to 'SUFFICIENT'.\n"
    "5. Populate citations with source, section, and passage_excerpt for evidence used."
)

RAG_USER_PROMPT: str = (
    "Documentation Evidence:\n"
    "---\n"
    "{context}\n"
    "---\n\n"
    "Question: {question}"
)

RAG_CONVERSATIONAL_USER_PROMPT: str = (
    "Recent Conversation History:\n"
    "{chat_history}\n\n"
    "Documentation Evidence:\n"
    "---\n"
    "{context}\n"
    "---\n\n"
    "Question: {question}"
)

INSUFFICIENT_ANSWER_FALLBACK: str = (
    "I do not have enough information in the indexed engineering documents "
    "to answer this question."
)


def get_rag_llm() -> BaseChatModel:
    """Return a configured chat model instance for RAG answers.

    Returns:
        BaseChatModel configured with zero temperature.
    """
    return get_chat_llm(temperature=0.0)


def _build_rag_chain(model: BaseChatModel, has_history: bool = False):
    """Build LCEL prompt and structured output runnable chain.

    Args:
        model: Configured BaseChatModel instance.
        has_history: Whether to use conversational prompt template.

    Returns:
        Runnable chain accepting inputs.
    """
    user_prompt = RAG_CONVERSATIONAL_USER_PROMPT if has_history else RAG_USER_PROMPT
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            ("human", user_prompt),
        ]
    )
    return prompt | model.with_structured_output(AnswerResponse)


@traceable(
    name="2.3 Answer Generation (Gemini)",
    run_type=RUN_TYPE_LLM,
    tags=[TAG_EKIP, TAG_RAG, "synthesis"],
    metadata={META_MODULE: "app.chains.answer", "step": "2.3_synthesis"},
)
def _invoke_rag_llm(
    chain: Any,
    context_str: str,
    clean_query: str,
    chat_history: str = "",
) -> Any:
    """Invoke the structured RAG chain with traceable LLM span.

    Args:
        chain: Runnable LCEL pipeline.
        context_str: Formatted context evidence text.
        clean_query: Sanitized user query string.
        chat_history: Optional formatted dialogue context.

    Returns:
        Raw output from the model runnable.
    """
    payload = {"context": context_str, "question": clean_query}
    if chat_history:
        payload["chat_history"] = chat_history
    return chain.invoke(payload)


def _enrich_citations(
    citations: list[Citation],
    chunks: list[Document],
) -> list[Citation]:
    """Map visual and retrieval provenance metadata from chunks to citations.

    Args:
        citations: List of Citation models to enrich.
        chunks: Retrieved context chunks with metadata.

    Returns:
        List of enriched Citation models.
    """
    chunk_map = {
        (c.metadata.get("source"), c.metadata.get("section")): c.metadata
        for c in chunks
    }
    source_fallback = {c.metadata.get("source"): c.metadata for c in chunks}
    for cit in citations:
        meta = chunk_map.get((cit.source, cit.section)) or source_fallback.get(cit.source)
        if meta:
            cit.image_path = cit.image_path or meta.get("image_path")
            cit.page_number = cit.page_number or meta.get("page_number")
            cit.element_type = cit.element_type or meta.get("element_type")
            cit.retrieval_method = cit.retrieval_method or meta.get("retrieval_method")
            if cit.relevance_score is None:
                raw_score = meta.get("rerank_score")
                if raw_score is None:
                    raw_score = meta.get("score")
                if raw_score is not None:
                    cit.relevance_score = round(float(raw_score), 4)
    return citations


def _build_stage_fallback_response(stage: str, exc: Exception) -> AnswerResponse:
    """Create a fail-fast diagnostic AnswerResponse identifying the failing stage.

    Args:
        stage: Name of the RAG stage where the failure occurred.
        exc: Raised exception instance.

    Returns:
        Validated AnswerResponse with INSUFFICIENT status and diagnostic note.
    """
    fallback_msg = format_pipeline_fallback(stage, exc)
    logger.error(f"[Stage: {stage}] Halting without retries: {exc}")
    return AnswerResponse(
        answer=fallback_msg,
        citations=[],
        evidence_status=EvidenceStatus.INSUFFICIENT,
        confidence_note=f"Pipeline halted at stage '{stage}' ({type(exc).__name__}).",
    )


@traceable(
    name="2. RAG Pipeline",
    run_type=RUN_TYPE_CHAIN,
    tags=[TAG_EKIP, TAG_RAG],
    metadata={META_MODULE: "app.chains.answer", META_LAYER: "chain", "step": "2_rag_pipeline"},
)
def answer_question(
    query: str,
    top_k: int | None = None,
    min_score: float | None = None,
    llm: BaseChatModel | None = None,
    store: Chroma | None = None,
    history: list[ChatMessageRecord] | None = None,
    retrieval_query: str | None = None,
) -> AnswerResponse:
    """Answer a user query using indexed document evidence and optional chat history.

    Args:
        query: User's question text.
        top_k: Optional limit on retrieved chunks. Defaults to config.
        min_score: Optional similarity threshold. Defaults to config.
        llm: Optional chat model override. Defaults to configured model.
        store: Optional vector store override. Defaults to configured Chroma store.
        history: Optional list of recent dialogue turn records.
        retrieval_query: Optional condensed search query for document retrieval.

    Returns:
        Validated AnswerResponse with answer, citations, and evidence status.
    """
    clean_query = query.strip()
    if not clean_query:
        return AnswerResponse(
            answer=INSUFFICIENT_ANSWER_FALLBACK,
            citations=[],
            evidence_status=EvidenceStatus.INSUFFICIENT,
            confidence_note="Empty question provided.",
        )

    search_query = retrieval_query.strip() if retrieval_query else clean_query
    try:
        chunks = retrieve_chunks(search_query, top_k=top_k, min_score=min_score, store=store)
    except PipelineStageError as exc:
        return _build_stage_fallback_response(exc.stage, exc)
    except Exception as exc:
        return _build_stage_fallback_response("Document Retrieval", exc)

    if not chunks:
        return AnswerResponse(
            answer=INSUFFICIENT_ANSWER_FALLBACK,
            citations=[],
            evidence_status=EvidenceStatus.INSUFFICIENT,
            confidence_note="No document chunks passed retrieval relevance threshold.",
        )

    context_str = format_context(chunks)
    model = llm if llm is not None else get_rag_llm()
    history_str = format_history_for_llm(history) if history else ""
    chain = _build_rag_chain(model, has_history=bool(history_str.strip()))

    try:
        raw_response = _invoke_rag_llm(chain, context_str, clean_query, chat_history=history_str)
        response = (
            raw_response
            if isinstance(raw_response, AnswerResponse)
            else AnswerResponse.model_validate(raw_response)
        )
    except Exception as exc:
        return _build_stage_fallback_response("Answer Synthesis (LLM)", exc)

    if not response.citations and response.evidence_status != EvidenceStatus.INSUFFICIENT:
        response.citations = extract_citations(chunks)
    elif response.citations:
        response.citations = _enrich_citations(response.citations, chunks)

    add_trace_tags([f"evidence:{response.evidence_status.value}"])
    add_trace_metadata(
        {
            META_EVIDENCE_STATUS: response.evidence_status.value,
            META_CITATIONS_COUNT: len(response.citations),
            "sources_cited": [c.source for c in response.citations],
        }
    )
    return response
