"""app.chains.condense — Contextual conversational query condenser.

Rephrases follow-up questions containing pronouns or implicit references
into standalone engineering search queries using recent dialogue history.
"""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import traceable

from app.core.config import settings
from app.core.llm import get_chat_llm
from app.core.tracing import (
    META_LAYER,
    META_MODULE,
    RUN_TYPE_CHAIN,
    TAG_EKIP,
    add_trace_metadata,
    add_trace_tags,
)
from app.history.models import ChatMessageRecord
from app.history.storage import format_history_for_llm

CONDENSE_SYSTEM_PROMPT: str = (
    "You are a technical search query reformulator for an engineering documentation platform.\n"
    "Given a conversation history and a follow-up question, rephrase the follow-up question "
    "into a standalone technical search query that contains all necessary service names, "
    "system components, and technical specifications mentioned in the conversation.\n\n"
    "CRITICAL RULES:\n"
    "1. Do NOT answer the question. Only output the rephrased search query.\n"
    "2. Resolve all pronouns ('it', 'this', 'that', 'they') and vague references ('step 2', "
    "'the previous answer', 'the second option').\n"
    "3. If the question is already completely standalone and needs no context, output "
    "the original question exactly.\n"
    "4. Keep the rephrased query concise, factual, and optimized for technical document retrieval."
)


def get_condenser_llm() -> BaseChatModel:
    """Return a configured zero-temperature chat model instance for query condensing.

    Returns:
        BaseChatModel instance.
    """
    return get_chat_llm(temperature=0.0)


@traceable(
    name="1.1 Contextual Query Condenser",
    run_type=RUN_TYPE_CHAIN,
    tags=[TAG_EKIP, "condenser"],
    metadata={META_MODULE: "app.chains.condense", META_LAYER: "chain"},
)
def condense_query(
    query: str,
    history: list[ChatMessageRecord] | None = None,
    llm: BaseChatModel | None = None,
) -> str:
    """Rephrase follow-up query into standalone search query using chat history.

    Args:
        query: User's original follow-up question text.
        history: Optional list of recent dialogue turn records.
        llm: Optional chat model override.

    Returns:
        Standalone rephrased question string.
    """
    clean_query = query.strip()
    if not history or not settings.enable_query_rewriter:
        return clean_query

    history_text = format_history_for_llm(history)
    if not history_text.strip():
        return clean_query

    model = llm or get_condenser_llm()
    user_prompt = (
        f"Conversation History:\n{history_text}\n\n"
        f"Follow-up Question: {clean_query}\n\n"
        "Standalone Search Query:"
    )

    response = model.invoke([
        SystemMessage(content=CONDENSE_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ])

    rephrased = str(response.content).strip().strip('"').strip("'")
    if not rephrased:
        return clean_query

    add_trace_tags(["query:condensed"])
    add_trace_metadata({
        "original_query": clean_query,
        "condensed_query": rephrased,
        "history_turns": len(history),
    })
    return rephrased
