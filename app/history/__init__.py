"""app.history — Multi-session conversational memory and persistence subsystem."""

from app.history.models import ChatMessageRecord, ChatSessionRecord
from app.history.storage import (
    add_chat_message,
    clear_all_chat_history,
    create_session,
    delete_session,
    format_history_for_llm,
    get_db_path,
    get_session,
    get_session_messages,
    init_chat_db,
    list_sessions,
)

__all__ = [
    "ChatMessageRecord",
    "ChatSessionRecord",
    "add_chat_message",
    "clear_all_chat_history",
    "create_session",
    "delete_session",
    "format_history_for_llm",
    "get_db_path",
    "get_session",
    "get_session_messages",
    "init_chat_db",
    "list_sessions",
]
