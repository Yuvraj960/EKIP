"""app.history.models — Pydantic schemas for chat sessions and message records.

Defines typed schemas for conversation threads and individual dialogue turns
stored in the persistent SQLite chat database.
"""

from typing import Any

from pydantic import BaseModel, Field


class ChatMessageRecord(BaseModel):
    """Individual dialogue turn in a conversational thread.

    Attributes:
        id: Optional unique integer database primary key.
        session_id: Identifier of the parent chat session.
        role: Dialogue participant role ('user' or 'assistant').
        content: Message body text.
        evidence_status: Optional evidence grading for assistant answers.
        citations: List of citation dictionaries with provenance metadata.
        confidence_note: Optional explanatory confidence or missing context note.
        created_at: ISO-formatted timestamp string.
    """

    id: int | None = Field(default=None, description="Database primary key.")
    session_id: str = Field(description="Parent session identifier.")
    role: str = Field(description="Participant role ('user' or 'assistant').")
    content: str = Field(description="Message body text.")
    evidence_status: str | None = Field(
        default=None,
        description="Assessment of evidence sufficiency.",
    )
    citations: list[dict[str, Any]] = Field(
        default_factory=list,
        description="List of citation provenance dictionaries.",
    )
    confidence_note: str | None = Field(
        default=None,
        description="Optional explanatory confidence note.",
    )
    created_at: str | None = Field(
        default=None,
        description="ISO 8601 creation timestamp.",
    )


class ChatSessionRecord(BaseModel):
    """Conversational thread session record.

    Attributes:
        id: Unique alphanumeric session identifier.
        title: User-facing session title or first question snippet.
        created_at: ISO-formatted timestamp of session creation.
        updated_at: ISO-formatted timestamp of most recent activity.
        message_count: Total count of messages recorded in the session.
    """

    id: str = Field(description="Unique session identifier.")
    title: str = Field(description="Session display title.")
    created_at: str = Field(description="Session creation timestamp.")
    updated_at: str = Field(description="Latest update timestamp.")
    message_count: int = Field(default=0, description="Total message count.")
