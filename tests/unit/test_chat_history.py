"""tests.unit.test_chat_history — Unit tests for SQLite chat storage repository.

Tests database initialization, session lifecycle, message persistence,
cascade deletion, wipe operations, and prompt formatting.
"""

from pathlib import Path

from app.history.models import ChatMessageRecord, ChatSessionRecord
from app.history.storage import (
    add_chat_message,
    clear_all_chat_history,
    create_session,
    delete_session,
    format_history_for_llm,
    get_session,
    get_session_messages,
    init_chat_db,
    list_sessions,
)


def test_init_chat_db(tmp_path: Path) -> None:
    """Verify database initialization creates SQLite tables and parent directory."""
    db_file = tmp_path / "chat" / "test_chat.db"
    assert not db_file.exists()
    init_chat_db(db_file)
    assert db_file.exists()
    assert db_file.stat().st_size > 0


def test_create_and_get_session(tmp_path: Path) -> None:
    """Verify session creation and metadata lookup by ID."""
    db_file = tmp_path / "test_chat.db"
    sid = create_session(title="Kubernetes Troubleshooting", db_path=db_file)
    assert sid.startswith("sess_")

    session = get_session(sid, db_path=db_file)
    assert session is not None
    assert isinstance(session, ChatSessionRecord)
    assert session.id == sid
    assert session.title == "Kubernetes Troubleshooting"
    assert session.message_count == 0


def test_get_nonexistent_session(tmp_path: Path) -> None:
    """Verify looking up nonexistent session ID returns None."""
    db_file = tmp_path / "test_chat.db"
    session = get_session("nonexistent_id", db_path=db_file)
    assert session is None


def test_add_chat_message_flow(tmp_path: Path) -> None:
    """Verify recording dialogue turns and auto-updating session title."""
    db_file = tmp_path / "test_chat.db"
    sid = create_session(db_path=db_file)

    msg_id1 = add_chat_message(
        session_id=sid,
        role="user",
        content="How do I configure OAuth in auth service?",
        db_path=db_file,
    )
    assert msg_id1 > 0

    msg_id2 = add_chat_message(
        session_id=sid,
        role="assistant",
        content="Configure OAuth via oauth_config.yaml.",
        evidence_status="SUFFICIENT",
        citations=[{"source": "oauth.md", "section": "Setup"}],
        confidence_note="Fully verified in docs.",
        db_path=db_file,
    )
    assert msg_id2 > msg_id1

    messages = get_session_messages(sid, db_path=db_file)
    assert len(messages) == 2
    assert messages[0].role == "user"
    assert messages[0].content == "How do I configure OAuth in auth service?"
    assert messages[1].role == "assistant"
    assert messages[1].evidence_status == "SUFFICIENT"
    assert len(messages[1].citations) == 1
    assert messages[1].citations[0]["source"] == "oauth.md"

    session = get_session(sid, db_path=db_file)
    assert session is not None
    assert session.message_count == 2
    assert "OAuth in auth service" in session.title


def test_get_session_messages_limit(tmp_path: Path) -> None:
    """Verify chronological ordering and retrieval limit on dialogue turns."""
    db_file = tmp_path / "test_chat.db"
    sid = create_session(db_path=db_file)

    for i in range(6):
        add_chat_message(sid, role="user", content=f"Question {i}", db_path=db_file)

    recent = get_session_messages(sid, limit=3, db_path=db_file)
    assert len(recent) == 3
    assert recent[0].content == "Question 3"
    assert recent[1].content == "Question 4"
    assert recent[2].content == "Question 5"


def test_list_sessions_sorting(tmp_path: Path) -> None:
    """Verify list_sessions returns records sorted by most recent activity."""
    db_file = tmp_path / "test_chat.db"
    s1 = create_session(title="Thread 1", db_path=db_file)
    s2 = create_session(title="Thread 2", db_path=db_file)

    add_chat_message(s1, role="user", content="Update Thread 1", db_path=db_file)

    sessions = list_sessions(db_path=db_file)
    assert len(sessions) == 2
    assert sessions[0].id == s1
    assert sessions[1].id == s2


def test_delete_session_cascade(tmp_path: Path) -> None:
    """Verify deleting a session removes both session record and child messages."""
    db_file = tmp_path / "test_chat.db"
    sid = create_session(db_path=db_file)
    add_chat_message(sid, role="user", content="Hello", db_path=db_file)

    assert delete_session(sid, db_path=db_file) is True
    assert get_session(sid, db_path=db_file) is None
    assert get_session_messages(sid, db_path=db_file) == []


def test_clear_all_chat_history(tmp_path: Path) -> None:
    """Verify clear_all_chat_history purges all tables cleanly."""
    db_file = tmp_path / "test_chat.db"
    s1 = create_session(db_path=db_file)
    s2 = create_session(db_path=db_file)
    add_chat_message(s1, role="user", content="Hi 1", db_path=db_file)
    add_chat_message(s2, role="user", content="Hi 2", db_path=db_file)

    clear_all_chat_history(db_path=db_file)
    assert list_sessions(db_path=db_file) == []
    assert get_session_messages(s1, db_path=db_file) == []


def test_format_history_for_llm() -> None:
    """Verify converting ChatMessageRecord objects into multi-turn dialogue text."""
    records = [
        ChatMessageRecord(session_id="s1", role="user", content="Where is OAuth documented?"),
        ChatMessageRecord(
            session_id="s1", role="assistant", content="In docs/auth.md under Section 3."
        ),
    ]
    formatted = format_history_for_llm(records)
    assert "User: Where is OAuth documented?" in formatted
    assert "Assistant: In docs/auth.md under Section 3." in formatted
