"""tests.unit.test_bm25_store — Unit tests for app.retrieval.bm25_store."""

import json
from pathlib import Path
from unittest.mock import MagicMock

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from app.retrieval.bm25_store import (
    BM25_INDEX_FILENAME,
    BM25IndexStore,
    backfill_bm25_from_chroma,
    clear_bm25_cache,
    index_bm25_documents,
    tokenize_engineering_text,
)


def test_tokenize_engineering_text_preserves_identifiers_and_subtokens() -> None:
    """Verify exact error codes, snake_case, camelCase, and versions are tokenized properly."""
    tokens = tokenize_engineering_text("ERR_503_TIMEOUT in getAccessToken v2.4.1 /api/v1/ask")
    assert "err_503_timeout" in tokens
    assert "503" in tokens
    assert "getaccesstoken" in tokens
    assert "access" in tokens
    assert "token" in tokens
    assert "v2.4.1" in tokens


def test_bm25_save_load_roundtrip_and_exact_identifier_search(tmp_path: Path) -> None:
    """Verify JSON persistence, source deduplication, and exact error-code ranking."""
    clear_bm25_cache()
    chunks = [
        Document(
            page_content="Error ERR_503_UPSTREAM_TIMEOUT indicates gateway timeout.",
            metadata={"source": "errors.md", "chunk_id": "errors_001"},
        ),
        Document(
            page_content="Standard deployment guide for frontend static assets.",
            metadata={"source": "deploy.md", "chunk_id": "deploy_001"},
        ),
    ]
    count = index_bm25_documents(chunks, persist_dir=tmp_path)
    assert count == 2

    index_file = tmp_path / BM25_INDEX_FILENAME
    assert index_file.exists()
    raw_json = json.loads(index_file.read_text(encoding="utf-8"))
    assert raw_json["version"] == 1
    assert len(raw_json["records"]) == 2

    clear_bm25_cache()
    loaded = BM25IndexStore.load(tmp_path)
    hits = loaded.search("ERR_503_UPSTREAM_TIMEOUT", k=5)
    assert len(hits) == 1
    assert hits[0][0].metadata["chunk_id"] == "errors_001"
    assert hits[0][1] > 0.0


def test_bm25_source_deduplication_and_zero_score_exclusion(tmp_path: Path) -> None:
    """Verify re-indexing same source replaces old chunks and off-topic queries return empty."""
    clear_bm25_cache()
    old_doc = Document(
        page_content="Legacy token TTL is 10 minutes.",
        metadata={"source": "auth.md", "chunk_id": "auth_001"},
    )
    new_doc = Document(
        page_content="Updated JWT_EXPIRY_SEC is 3600 seconds.",
        metadata={"source": "auth.md", "chunk_id": "auth_001"},
    )
    index_bm25_documents([old_doc], persist_dir=tmp_path)
    index_bm25_documents([new_doc], persist_dir=tmp_path)

    loaded = BM25IndexStore.load(tmp_path)
    assert len(loaded.records) == 1
    assert loaded.search("mattar paneer recipe", k=5) == []
    assert len(loaded.search("JWT_EXPIRY_SEC", k=5)) == 1


def test_backfill_bm25_from_chroma(tmp_path: Path) -> None:
    """Verify missing bm25_index.json is lazily reconstructed from ChromaDB documents."""
    clear_bm25_cache()
    mock_chroma = MagicMock(spec=Chroma)
    mock_chroma.get.return_value = {
        "documents": ["Redis cluster failover takes 15 seconds."],
        "metadatas": [{"source": "redis.md", "chunk_id": "redis_001"}],
    }

    store = backfill_bm25_from_chroma(mock_chroma, persist_dir=tmp_path)
    assert (tmp_path / BM25_INDEX_FILENAME).exists()
    hits = store.search("Redis failover", k=3)
    assert len(hits) == 1
    assert hits[0][0].metadata["source"] == "redis.md"
