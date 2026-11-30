"""app.history.storage — SQLite repository for chat sessions and message persistence.

Provides transactional SQLite storage for multi-session conversational history,
message ordering, citation payload serialization, and database lifecycle management.
"""

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.history.models import ChatMessageRecord, ChatSessionRecord

DEFAULT_SESSION_PREFIX: str = "sess_"
DEFAULT_SESSION_TITLE: str = "New Conversation"


def get_db_path(base_dir: Path | None = None) -> Path:
    """Return filesystem path to SQLite conversation database.

    Args:
        base_dir: Optional override for chat history directory.

    Returns:
        Path to conversations.db.
    """
    directory = base_dir or Path(settings.chat_history_dir)
    return directory / settings.chat_history_db_filename


def init_chat_db(db_path: Path | None = None) -> None:
    """Initialize SQLite database tables and indexes if not already present.

    Args:
        db_path: Optional explicit database path override.
    """
    target = db_path or get_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(target) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                evidence_status TEXT,
                citations_json TEXT,
                confidence_note TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions (id) ON DELETE CASCADE
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages (session_id, id);"
        )
        conn.commit()


def create_session(
    title: str | None = None,
    session_id: str | None = None,
    db_path: Path | None = None,
) -> str:
    """Create a new conversational session thread.

    Args:
        title: Optional title string. Defaults to 'New Conversation'.
        session_id: Optional explicit session ID override.
        db_path: Optional explicit database path override.

    Returns:
        String session ID.
    """
    init_chat_db(db_path)
    target = db_path or get_db_path()
    sid = session_id or f"{DEFAULT_SESSION_PREFIX}{uuid.uuid4().hex[:12]}"
    now_iso = datetime.now(UTC).isoformat()
    session_title = (title or DEFAULT_SESSION_TITLE).strip()[:80]

    with sqlite3.connect(target) as conn:
        conn.execute(
            "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?);",
            (sid, session_title, now_iso, now_iso),
        )
        conn.commit()
    return sid


def list_sessions(db_path: Path | None = None) -> list[ChatSessionRecord]:
    """Retrieve all conversational sessions with message counts, sorted by recent update.

    Args:
        db_path: Optional database path override.

    Returns:
        List of ChatSessionRecord models.
    """
    init_chat_db(db_path)
    target = db_path or get_db_path()
    query = """
        SELECT s.id, s.title, s.created_at, s.updated_at, COUNT(m.id) as msg_count
        FROM sessions s
        LEFT JOIN messages m ON s.id = m.session_id
        GROUP BY s.id
        ORDER BY s.updated_at DESC;
    """
    records: list[ChatSessionRecord] = []
    with sqlite3.connect(target) as conn:
        cursor = conn.cursor()
        for row in cursor.execute(query).fetchall():
            records.append(
                ChatSessionRecord(
                    id=row[0],
                    title=row[1],
                    created_at=row[2],
                    updated_at=row[3],
                    message_count=row[4],
                )
            )
    return records


def get_session(session_id: str, db_path: Path | None = None) -> ChatSessionRecord | None:
    """Fetch metadata for a single session thread.

    Args:
        session_id: Session identifier.
        db_path: Optional database path override.

    Returns:
        ChatSessionRecord if found, else None.
    """
    init_chat_db(db_path)
    target = db_path or get_db_path()
    query = """
        SELECT s.id, s.title, s.created_at, s.updated_at, COUNT(m.id) as msg_count
        FROM sessions s
        LEFT JOIN messages m ON s.id = m.session_id
        WHERE s.id = ?
        GROUP BY s.id;
    """
    with sqlite3.connect(target) as conn:
        cursor = conn.cursor()
        row = cursor.execute(query, (session_id,)).fetchone()
        if not row:
            return None
        return ChatSessionRecord(
            id=row[0],
            title=row[1],
            created_at=row[2],
            updated_at=row[3],
            message_count=row[4],
        )


def get_session_messages(
    session_id: str,
    limit: int | None = None,
    db_path: Path | None = None,
) -> list[ChatMessageRecord]:
    """Retrieve chronologically ordered dialogue turns for a session.

    Args:
        session_id: Session identifier.
        limit: Optional maximum number of recent messages to return.
        db_path: Optional database path override.

    Returns:
        List of ChatMessageRecord objects in chronological order.
    """
    init_chat_db(db_path)
    target = db_path or get_db_path()

    if limit is not None and limit > 0:
        query = """
            SELECT id, session_id, role, content, evidence_status, citations_json,
                   confidence_note, created_at
            FROM (
                SELECT * FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
            ) sub
            ORDER BY id ASC;
        """
        params: tuple[Any, ...] = (session_id, limit)
    else:
        query = """
            SELECT id, session_id, role, content, evidence_status, citations_json,
                   confidence_note, created_at
            FROM messages
            WHERE session_id = ?
            ORDER BY id ASC;
        """
        params = (session_id,)

    messages: list[ChatMessageRecord] = []
    with sqlite3.connect(target) as conn:
        cursor = conn.cursor()
        for row in cursor.execute(query, params).fetchall():
            citations = []
            if row[5]:
                try:
                    citations = json.loads(row[5])
                except Exception:
                    citations = []
            messages.append(
                ChatMessageRecord(
                    id=row[0],
                    session_id=row[1],
                    role=row[2],
                    content=row[3],
                    evidence_status=row[4],
                    citations=citations,
                    confidence_note=row[6],
                    created_at=row[7],
                )
            )
    return messages


def add_chat_message(
    session_id: str,
    role: str,
    content: str,
    evidence_status: str | None = None,
    citations: list[dict[str, Any]] | None = None,
    confidence_note: str | None = None,
    db_path: Path | None = None,
) -> int:
    """Record a dialogue turn and update the session's timestamp and title.

    Args:
        session_id: Target session identifier.
        role: Message author ('user' or 'assistant').
        content: Message body text.
        evidence_status: Optional evaluation grading string.
        citations: Optional list of citation dictionary payloads.
        confidence_note: Optional explanatory note.
        db_path: Optional database path override.

    Returns:
        Integer primary key of inserted message record.
    """
    init_chat_db(db_path)
    target = db_path or get_db_path()
    now_iso = datetime.now(UTC).isoformat()
    cit_json = json.dumps(citations or []) if citations else None

    with sqlite3.connect(target) as conn:
        # Auto-create session if it doesn't exist
        query = "SELECT id, title FROM sessions WHERE id = ?;"
        sess = conn.execute(query, (session_id,)).fetchone()
        if not sess:
            title = content.strip()[:60] if role == "user" else DEFAULT_SESSION_TITLE
            conn.execute(
                "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?);",
                (session_id, title, now_iso, now_iso),
            )
        elif role == "user" and sess[1] == DEFAULT_SESSION_TITLE:
            # Upgrade default title using first user question
            conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?;",
                (content.strip()[:60], now_iso, session_id),
            )
        else:
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?;",
                (now_iso, session_id),
            )

        cursor = conn.execute(
            """
            INSERT INTO messages (
                session_id, role, content, evidence_status, citations_json,
                confidence_note, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (session_id, role, content, evidence_status, cit_json, confidence_note, now_iso),
        )
        conn.commit()
        return int(cursor.lastrowid or 0)


def delete_session(session_id: str, db_path: Path | None = None) -> bool:
    """Delete a conversation thread and all its dialogue turns.

    Args:
        session_id: Session identifier to remove.
        db_path: Optional database path override.

    Returns:
        True if session existed and was deleted, False otherwise.
    """
    init_chat_db(db_path)
    target = db_path or get_db_path()
    with sqlite3.connect(target) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        cursor = conn.execute("DELETE FROM sessions WHERE id = ?;", (session_id,))
        conn.commit()
        return cursor.rowcount > 0


def clear_all_chat_history(db_path: Path | None = None) -> None:
    """Purge all conversation threads and messages from the database.

    Args:
        db_path: Optional database path override.
    """
    target = db_path or get_db_path()
    if target.exists():
        with sqlite3.connect(target) as conn:
            conn.execute("DELETE FROM messages;")
            conn.execute("DELETE FROM sessions;")
            conn.commit()


def format_history_for_llm(messages: list[ChatMessageRecord]) -> str:
    """Format dialogue records into a clean conversational context string for LLM prompts.

    Args:
        messages: List of chat message records in chronological order.

    Returns:
        Formatted multi-turn dialogue string.
    """
    if not messages:
        return ""
    lines: list[str] = []
    for msg in messages:
        prefix = "User" if msg.role == "user" else "Assistant"
        lines.append(f"{prefix}: {msg.content.strip()}")
    return "\n".join(lines)
