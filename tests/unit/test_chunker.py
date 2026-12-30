"""tests.unit.test_chunker — Unit tests for app.ingestion.chunker."""

from unittest.mock import MagicMock

from langchain_core.documents import Document

from app.core.config import ChunkingStrategy
from app.ingestion.chunker import (
    chunk_documents,
    extract_section,
    extract_title,
)


def test_short_doc_produces_at_least_one_chunk(sample_document: Document) -> None:
    """Verify that a short document produces at least one chunk."""
    chunks = chunk_documents([sample_document])
    assert len(chunks) >= 1
    assert "The token is validated" in chunks[0].page_content


def test_long_doc_produces_multiple_chunks(sample_long_document: Document) -> None:
    """Verify that a document exceeding chunk size produces multiple chunks."""
    chunks = chunk_documents([sample_long_document], chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1


def test_all_chunks_have_required_metadata(sample_long_document: Document) -> None:
    """Verify every chunk has source, title, section, and chunk_id in metadata."""
    chunks = chunk_documents([sample_long_document], chunk_size=300, chunk_overlap=50)
    for chunk in chunks:
        assert "source" in chunk.metadata
        assert "title" in chunk.metadata
        assert "section" in chunk.metadata
        assert "chunk_id" in chunk.metadata
        assert chunk.metadata["source"] == "system_architecture.md"
        assert chunk.metadata["title"] == "System Architecture"


def test_chunk_ids_are_unique(sample_long_document: Document) -> None:
    """Verify chunk_id values are strictly unique across chunks."""
    chunks = chunk_documents([sample_long_document], chunk_size=200, chunk_overlap=30)
    chunk_ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))
    assert all(cid.startswith("system_architecture_") for cid in chunk_ids)


def test_chunk_size_bounds(sample_long_document: Document) -> None:
    """Verify chunk text length does not exceed chunk_size + chunk_overlap."""
    chunk_size = 250
    chunk_overlap = 50
    chunks = chunk_documents(
        [sample_long_document],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    max_allowed = chunk_size + chunk_overlap
    for chunk in chunks:
        assert len(chunk.page_content) <= max_allowed


def test_extract_title_from_heading() -> None:
    """Verify title is parsed from the first level-1 markdown heading."""
    doc = Document(page_content="# Deployment Playbook\n\nSteps here.", metadata={})
    assert extract_title(doc) == "Deployment Playbook"


def test_extract_title_fallback_to_source() -> None:
    """Verify title falls back to humanized filename if no h1 is present."""
    doc = Document(page_content="No heading content", metadata={"source": "api_reference.md"})
    assert extract_title(doc) == "Api Reference"


def test_extract_section_nearest_heading() -> None:
    """Verify extract_section picks the nearest heading above cursor position."""
    text = "# Title\n\n## Section One\nText 1\n\n## Section Two\nText 2"
    assert extract_section(text, position=0) == "Title"
    assert extract_section(text, position=25) == "Section One"
    assert extract_section(text, position=55) == "Section Two"


def test_empty_document_produces_no_chunks() -> None:
    """Verify that empty or whitespace-only documents produce zero chunks."""
    empty_doc = Document(page_content="   \n\n   ", metadata={"source": "empty.md"})
    chunks = chunk_documents([empty_doc])
    assert chunks == []


def test_markdown_hierarchy_and_code_fence_protection() -> None:
    """Verify Markdown splitter ignores # comments inside code fences and keeps blocks intact."""
    md_text = (
        "# Deployment Guide\n\n"
        "## Rollback Procedure\n\n"
        "Run the script below:\n\n"
        "```bash\n"
        "# This comment is NOT a markdown heading\n"
        "kubectl rollout undo deployment/api\n"
        "```\n"
    )
    doc = Document(page_content=md_text, metadata={"source": "deploy.md", "extension": "md"})
    chunks = chunk_documents([doc], chunk_size=600, chunk_overlap=50)

    assert len(chunks) >= 1
    code_chunks = [c for c in chunks if c.metadata.get("has_code_block")]
    assert len(code_chunks) == 1
    assert "kubectl rollout undo deployment/api" in code_chunks[0].page_content
    assert code_chunks[0].metadata["section"] == "Rollback Procedure"
    assert "Deployment Guide > Rollback Procedure" in code_chunks[0].metadata["section_hierarchy"]


def test_markdown_table_stays_atomic() -> None:
    """Verify Markdown tables are preserved atomically and flagged in metadata."""
    md_text = (
        "# API Codes\n\n"
        "## Error Matrix\n\n"
        "| Code | Meaning | Action |\n"
        "|------|---------|--------|\n"
        "| ERR_503 | Upstream timeout | Retry with backoff |\n"
        "| ERR_401 | Expired JWT | Refresh token |\n"
    )
    doc = Document(page_content=md_text, metadata={"source": "errors.md", "extension": "md"})
    chunks = chunk_documents([doc], chunk_size=500, chunk_overlap=50)

    table_chunks = [c for c in chunks if c.metadata.get("has_table")]
    assert len(table_chunks) == 1
    assert "ERR_503" in table_chunks[0].page_content
    assert "ERR_401" in table_chunks[0].page_content


def test_yaml_and_json_structural_splitting() -> None:
    """Verify YAML and JSON documents split cleanly by top-level keys."""
    yaml_doc = Document(
        page_content="database:\n  host: db.local\n  port: 5432\ncache:\n  engine: redis\n",
        metadata={"source": "config.yaml", "extension": "yaml"},
    )
    json_doc = Document(
        page_content='{"auth": {"ttl": 3600}, "limits": {"rpm": 120}}',
        metadata={"source": "limits.json", "extension": "json"},
    )
    yaml_chunks = chunk_documents([yaml_doc], chunk_size=400, chunk_overlap=20)
    json_chunks = chunk_documents([json_doc], chunk_size=400, chunk_overlap=20)

    assert any(c.metadata["section"] == "database" for c in yaml_chunks)
    assert any(c.metadata["section"] == "cache" for c in yaml_chunks)
    assert len(json_chunks) >= 1


def test_semantic_chunking_fails_fast_gracefully_without_crashing() -> None:
    """Verify broken embedding model trips batch circuit breaker after 1 failure."""
    long_prose = " ".join(f"Engineering sentence number {i} describes timeouts." for i in range(40))
    doc_a = Document(
        page_content=long_prose,
        metadata={"source": "notes_a.txt", "extension": "txt"},
    )
    doc_b = Document(
        page_content=long_prose,
        metadata={"source": "notes_b.txt", "extension": "txt"},
    )

    broken_emb = MagicMock()
    broken_emb.embed_documents.side_effect = RuntimeError("429 Quota exceeded")

    chunks = chunk_documents(
        [doc_a, doc_b],
        chunk_size=250,
        chunk_overlap=30,
        strategy=ChunkingStrategy.HYBRID,
        embeddings=broken_emb,
    )
    assert len(chunks) > 2
    assert broken_emb.embed_documents.call_count == 1
