"""app.retrieval.bm25_store — Persistent per-archive BM25 lexical index.

Maintains a safe, UTF-8 JSON-persisted BM25Okapi index inside each archive
sub-database directory alongside ChromaDB (`bm25_index.json`). Features an
engineering-aware tokenizer that preserves exact identifiers (error codes,
env vars, camelCase, snake_case, version strings) alongside sub-tokens.

Usage:
    from app.retrieval.bm25_store import BM25IndexStore, index_bm25_documents
    index_bm25_documents(chunks, persist_dir=Path("data/chroma_db/auth_docs"))
"""

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langsmith import traceable
from rank_bm25 import BM25Okapi

from app.core.logging import get_logger
from app.core.tracing import (
    META_CHUNKS_COUNT,
    META_MODULE,
    RUN_TYPE_CHAIN,
    TAG_EKIP,
    TAG_INGESTION,
    add_trace_metadata,
)

logger = get_logger(__name__)

BM25_INDEX_FILENAME: str = "bm25_index.json"
TOKEN_REGEX = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_./:-]*[a-zA-Z0-9]|[a-zA-Z0-9]+")
CAMEL_SPLIT_REGEX = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
SUBTOKEN_SPLIT_REGEX = re.compile(r"[_./:-]+")

# In-memory cache keyed by resolved path -> (mtime_ns, BM25IndexStore)
_INDEX_CACHE: dict[Path, tuple[int, "BM25IndexStore"]] = {}


def tokenize_engineering_text(text: str) -> list[str]:
    """Tokenize technical documentation preserving exact identifiers and sub-tokens.

    Examples:
        'ERR_503_TIMEOUT' -> ['err_503_timeout', 'err', '503', 'timeout']
        'getAccessToken'  -> ['getaccesstoken', 'get', 'access', 'token']
        'v2.4.1'          -> ['v2.4.1', 'v2', '4', '1']

    Args:
        text: Input document or query text.

    Returns:
        List of lowercased lexical tokens for BM25Okapi scoring.
    """
    if not text or not text.strip():
        return []

    tokens: list[str] = []
    for raw_match in TOKEN_REGEX.findall(text):
        lower_exact = raw_match.lower()
        tokens.append(lower_exact)

        sub_parts = SUBTOKEN_SPLIT_REGEX.split(raw_match)
        expanded: list[str] = []
        for part in sub_parts:
            if not part:
                continue
            camel_parts = CAMEL_SPLIT_REGEX.split(part)
            expanded.extend(p.lower() for p in camel_parts if p)

        for sub in expanded:
            if sub != lower_exact and len(sub) >= 1:
                tokens.append(sub)

    return tokens


def clear_bm25_cache() -> None:
    """Clear the in-memory BM25 index cache (used on reset or in unit tests)."""
    _INDEX_CACHE.clear()


class BM25IndexStore:
    """JSON-persisted BM25Okapi lexical store scoped to a single archive directory.

    Attributes:
        index_path: Filesystem path to the JSON index file.
        records: Stored list of chunk payload dictionaries.
    """

    def __init__(
        self,
        index_path: Path,
        records: list[dict[str, Any]] | None = None,
    ) -> None:
        """Initialize a BM25IndexStore instance.

        Args:
            index_path: Path to `bm25_index.json`.
            records: Optional pre-loaded list of chunk dictionaries.
        """
        self.index_path = index_path
        self.records: list[dict[str, Any]] = records or []
        self._bm25: BM25Okapi | None = None
        self._rebuild_engine()

    def _rebuild_engine(self) -> None:
        """Build the in-memory BM25Okapi scorer with Lucene positive IDF smoothing."""
        if not self.records:
            self._bm25 = None
            return
        corpus_tokens = [rec.get("tokens") or [] for rec in self.records]
        if any(corpus_tokens):
            engine = BM25Okapi(corpus_tokens)
            total_docs = len(corpus_tokens)
            doc_freq: Counter[str] = Counter()
            for tokens in corpus_tokens:
                doc_freq.update(set(tokens))
            # Apply Lucene positive IDF: ln(1 + (N - df + 0.5) / (df + 0.5))
            # Prevents zero/negative IDF scores on small 1-2 chunk archives.
            engine.idf = {
                word: math.log(1.0 + (total_docs - freq + 0.5) / (freq + 0.5))
                for word, freq in doc_freq.items()
            }
            self._bm25 = engine
        else:
            self._bm25 = None

    def upsert_documents(self, chunks: list[Document]) -> int:
        """Insert or replace chunks by source filename and rebuild BM25 engine.

        Args:
            chunks: List of LangChain Document chunks to index.

        Returns:
            Number of chunks added.
        """
        if not chunks:
            return 0

        incoming_sources = {
            str(c.metadata.get("source", ""))
            for c in chunks
            if c.metadata.get("source")
        }
        if incoming_sources:
            self.records = [
                rec
                for rec in self.records
                if str(rec.get("metadata", {}).get("source", "")) not in incoming_sources
            ]

        for chunk in chunks:
            self.records.append(
                {
                    "chunk_id": str(chunk.metadata.get("chunk_id", "")),
                    "page_content": chunk.page_content,
                    "metadata": dict(chunk.metadata),
                    "tokens": tokenize_engineering_text(chunk.page_content),
                }
            )

        self._rebuild_engine()
        return len(chunks)

    def save(self) -> None:
        """Persist BM25 corpus records safely as UTF-8 JSON (zero pickle)."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "records": self.records}
        self.index_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        try:
            mtime = self.index_path.stat().st_mtime_ns
            _INDEX_CACHE[self.index_path.resolve()] = (mtime, self)
        except OSError:
            pass

    @classmethod
    def load(cls, persist_dir: Path) -> "BM25IndexStore":
        """Load a BM25IndexStore from disk using mtime-validated in-memory caching.

        Args:
            persist_dir: Archive sub-database directory containing `bm25_index.json`.

        Returns:
            Loaded BM25IndexStore (empty if file does not exist or is unreadable).
        """
        index_path = persist_dir / BM25_INDEX_FILENAME
        resolved = index_path.resolve()
        if not index_path.exists():
            return cls(index_path=index_path, records=[])

        try:
            mtime = index_path.stat().st_mtime_ns
            cached = _INDEX_CACHE.get(resolved)
            if cached and cached[0] == mtime:
                return cached[1]

            raw = json.loads(index_path.read_text(encoding="utf-8"))
            records = raw.get("records", []) if isinstance(raw, dict) else []
            store = cls(index_path=index_path, records=records)
            _INDEX_CACHE[resolved] = (mtime, store)
            return store
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                f"[Stage: BM25 Load] Could not read {index_path} ({exc}); starting fresh index."
            )
            return cls(index_path=index_path, records=[])

    def search(self, query: str, k: int = 20) -> list[tuple[Document, float]]:
        """Execute BM25Okapi lexical search and return positive-scoring Documents.

        Args:
            query: User search query string.
            k: Maximum number of lexical candidates to return.

        Returns:
            List of (Document, bm25_score) sorted descending by score.
        """
        if not self._bm25 or not self.records or k <= 0:
            return []

        query_tokens = tokenize_engineering_text(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        scored_indices = [
            (idx, float(score)) for idx, score in enumerate(scores) if float(score) > 0.0
        ]
        scored_indices.sort(key=lambda item: item[1], reverse=True)

        results: list[tuple[Document, float]] = []
        for idx, score in scored_indices[:k]:
            rec = self.records[idx]
            doc = Document(
                page_content=str(rec.get("page_content", "")),
                metadata=dict(rec.get("metadata", {})),
            )
            results.append((doc, round(score, 4)))
        return results


def backfill_bm25_from_chroma(store: Chroma, persist_dir: Path) -> BM25IndexStore:
    """Lazily reconstruct a missing BM25 index from documents stored in ChromaDB.

    Args:
        store: Existing Chroma vector store for the archive.
        persist_dir: Archive persistence directory where `bm25_index.json` belongs.

    Returns:
        Populated and persisted BM25IndexStore instance.
    """
    index_path = persist_dir / BM25_INDEX_FILENAME
    bm25_store = BM25IndexStore(index_path=index_path)

    try:
        snapshot = store.get(include=["documents", "metadatas"])
        raw_docs = snapshot.get("documents") or []
        raw_metas = snapshot.get("metadatas") or []
        docs: list[Document] = []
        for content, meta in zip(raw_docs, raw_metas, strict=False):
            if content:
                docs.append(Document(page_content=str(content), metadata=dict(meta or {})))

        if docs:
            bm25_store.upsert_documents(docs)
            bm25_store.save()
            logger.info(
                f"[Stage: BM25 Backfill] Built {BM25_INDEX_FILENAME} with {len(docs)} chunks "
                f"for archive '{persist_dir.name}'."
            )
    except Exception as exc:
        logger.warning(
            f"[Stage: BM25 Backfill] Skipping backfill for '{persist_dir.name}': {exc}"
        )

    return bm25_store


@traceable(
    name="ingestion.index_bm25",
    run_type=RUN_TYPE_CHAIN,
    tags=[TAG_EKIP, TAG_INGESTION, "bm25"],
    metadata={META_MODULE: "app.retrieval.bm25_store"},
)
def index_bm25_documents(chunks: list[Document], persist_dir: Path) -> int:
    """Index chunks into the archive's persistent BM25 lexical store.

    Args:
        chunks: List of chunk Document objects (text + multimodal visual).
        persist_dir: Target persistence directory matching ChromaDB sub-database.

    Returns:
        Number of chunks indexed into BM25.
    """
    if not chunks:
        return 0

    store = BM25IndexStore.load(persist_dir)
    count = store.upsert_documents(chunks)
    store.save()

    add_trace_metadata(
        {
            META_CHUNKS_COUNT: count,
            "bm25_index_path": str(store.index_path),
            "total_records": len(store.records),
        }
    )
    return count
