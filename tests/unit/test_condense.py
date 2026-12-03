"""tests.unit.test_condense — Unit tests for contextual query condenser chain.

Tests standalone query rewriting, pronoun resolution, zero-overhead shortcuts,
and safe fallback behaviors.
"""

from unittest.mock import MagicMock

from langchain_core.messages import AIMessage

from app.chains.condense import CONDENSE_SYSTEM_PROMPT, condense_query
from app.history.models import ChatMessageRecord


def test_condense_query_empty_history() -> None:
    """Verify condense_query returns original query without invoking LLM when history is empty."""
    mock_llm = MagicMock()
    result = condense_query("What is the timeout?", history=[], llm=mock_llm)
    assert result == "What is the timeout?"
    mock_llm.invoke.assert_not_called()


def test_condense_query_none_history() -> None:
    """Verify condense_query handles None history gracefully without LLM calls."""
    mock_llm = MagicMock()
    result = condense_query("Where is the deployment guide?", history=None, llm=mock_llm)
    assert result == "Where is the deployment guide?"
    mock_llm.invoke.assert_not_called()


def test_condense_query_with_history() -> None:
    """Verify condense_query invokes LLM to resolve pronouns using dialogue turns."""
    history = [
        ChatMessageRecord(
            session_id="s1",
            role="user",
            content="How does the token refresh mechanism work in auth service?",
        ),
        ChatMessageRecord(
            session_id="s1",
            role="assistant",
            content="Auth service issues refresh tokens valid for 7 days via /auth/refresh.",
        ),
    ]

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(
        content="What is the timeout for token refresh in the auth service?"
    )

    result = condense_query("What is the timeout for this?", history=history, llm=mock_llm)

    assert result == "What is the timeout for token refresh in the auth service?"
    mock_llm.invoke.assert_called_once()
    call_args = mock_llm.invoke.call_args[0][0]
    assert call_args[0].content == CONDENSE_SYSTEM_PROMPT
    assert "token refresh mechanism work in auth service" in call_args[1].content
    assert "What is the timeout for this?" in call_args[1].content


def test_condense_query_empty_llm_fallback() -> None:
    """Verify condense_query falls back to original question if LLM returns blank response."""
    history = [
        ChatMessageRecord(session_id="s1", role="user", content="Explain rate limits."),
    ]
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content="   ")

    result = condense_query("What is the limit?", history=history, llm=mock_llm)
    assert result == "What is the limit?"
