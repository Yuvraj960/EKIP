"""app.core.config — Application settings and configuration.

Loads all configuration values from environment variables or .env file using
Pydantic BaseSettings. Enforces typed access to all project settings and
supports both HOSTED and LOCAL inference/embedding engines.

Usage:
    from app.core.config import settings
    print(settings.inference_model)
"""

from enum import StrEnum
from typing import Any

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class EngineType(StrEnum):
    """Engine backend type for LLM inference or embedding computations."""

    HOSTED = "HOSTED"
    LOCAL = "LOCAL"


class ChunkingStrategy(StrEnum):
    """Document chunking strategy for ingestion."""

    HYBRID = "HYBRID"
    DOCUMENT_AWARE = "DOCUMENT_AWARE"
    SEMANTIC = "SEMANTIC"
    RECURSIVE = "RECURSIVE"


class RerankerBackend(StrEnum):
    """Cross-encoder reranker runtime backend."""

    FLASHRANK = "FLASHRANK"
    CROSS_ENCODER = "CROSS_ENCODER"
    NONE = "NONE"


def _resolve_api_key(data: dict[str, Any]) -> str:
    """Extract primary or fallback API key from settings data."""
    gemini_key = data.get("gemini_api_key") or data.get("GEMINI_API_KEY")
    google_key = data.get("google_api_key") or data.get("GOOGLE_API_KEY")
    return str(gemini_key or google_key or "")


def _resolve_model(data: dict[str, Any], primary: str, legacy: str, default: str) -> str:
    """Extract model name with fallback to legacy key and default value."""
    val = (
        data.get(primary.lower())
        or data.get(primary.upper())
        or data.get(legacy.lower())
        or data.get(legacy.upper())
    )
    return str(val or default)


def _resolve_engine(data: dict[str, Any], key: str) -> str:
    """Normalize engine string to uppercase EngineType value."""
    val = data.get(key.lower()) or data.get(key.upper())
    return str(val).strip().upper() if val else EngineType.HOSTED.value


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file.

    Attributes:
        gemini_api_key: Primary API key for Google Gemini model access.
        google_api_key: Backward-compatible alias for Gemini API key.
        ollama_or_any_local_endpoint: Base URL for local Ollama/OpenAI API endpoint.
        inference_engine: Engine type for text generation (HOSTED or LOCAL).
        embedding_engine: Engine type for vector embeddings (HOSTED or LOCAL).
        inference_model: Model identifier used for chat/answer generation.
        embedding_model: Model identifier used for vector embeddings.
        chat_model: Backward-compatible alias for inference_model.
        embed_model: Backward-compatible alias for embedding_model.
        langsmith_api_key: API key for LangSmith tracing and evaluation.
        langsmith_project: Project name in LangSmith.
        langsmith_tracing: Whether LangSmith tracing is enabled.
        langsmith_tracing_v2: Whether LangSmith v2 tracing is enabled.
        langsmith_endpoint: LangSmith API endpoint URL.
        chroma_persist_dir: Local directory where ChromaDB stores index data.
        chroma_collection_name: Name of the ChromaDB collection for documents.
        retrieval_top_k: Number of chunks retrieved during similarity search.
        retrieval_min_score: Minimum similarity score threshold for chunks.
        chunk_size: Target size in characters for document chunks.
        chunk_overlap: Overlap in characters between adjacent chunks.
        api_host: Host interface for FastAPI server.
        api_port: Port number for FastAPI server.
        log_level: Logging severity level (e.g. INFO, DEBUG).
        uploaded_docs_dir: Local directory for unpacked uploaded documents.
        vision_engine: Engine type for visual element processing (HOSTED or LOCAL).
        vision_model: Model identifier for vision analysis (diagrams, tables).
        enable_multimodal: Whether to extract and index visual elements.
        min_image_dimension: Minimum pixel width/height to filter out small icons.
        chat_history_dir: Local directory where SQLite chat database is stored.
        chat_history_db_filename: Filename for the SQLite conversation database.
        chat_history_max_turns: Maximum recent conversation turns provided for context.
        enable_query_rewriter: Whether to condense follow-up queries for retrieval.
        chunking_strategy: Chunking mode (HYBRID, DOCUMENT_AWARE, SEMANTIC, RECURSIVE).
        semantic_breakpoint_percentile: Cosine distance percentile for semantic splits.
        min_chunk_size: Minimum character size before merging tiny orphan fragments.
        prepend_section_context: Whether to prepend document/section header context.
        enable_hybrid_search: Whether to combine BM25 lexical search with vector search.
        hybrid_vector_weight: RRF weight applied to dense vector search rankings.
        hybrid_bm25_weight: RRF weight applied to BM25 lexical search rankings.
        hybrid_rrf_k: Smoothing constant k in Reciprocal Rank Fusion formula.
        retrieval_candidate_multiplier: Over-fetch factor for stage-1 candidate pool.
        retrieval_vector_floor: Relaxed vector similarity floor when reranker is active.
        enable_reranker: Whether to execute second-stage cross-encoder reranking.
        reranker_backend: Cross-encoder runtime backend (FLASHRANK, CROSS_ENCODER, NONE).
        reranker_model: Model identifier for the cross-encoder reranker.
        reranker_min_score: Minimum calibrated reranker relevance score (0.0 to 1.0).
        reranker_cache_dir: Local directory where ONNX reranker weights are cached.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    google_api_key: str = ""
    ollama_or_any_local_endpoint: str = "http://localhost:11434"
    inference_engine: EngineType = EngineType.HOSTED
    embedding_engine: EngineType = EngineType.HOSTED
    inference_model: str = "gemini-3.1-flash-lite"
    embedding_model: str = "models/gemini-embedding-001"
    chat_model: str = ""
    embed_model: str = ""

    langsmith_api_key: str = ""
    langsmith_project: str = "ekip"
    langsmith_tracing: bool = True
    langsmith_tracing_v2: bool = True
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    chroma_persist_dir: str = "./data/chroma_db"
    chroma_collection_name: str = "ekip_docs"
    retrieval_top_k: int = 5
    retrieval_min_score: float = 0.35
    chunk_size: int = 1000
    chunk_overlap: int = 200
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"
    uploaded_docs_dir: str = "./data/uploaded_docs"
    vision_engine: EngineType = EngineType.HOSTED
    vision_model: str = "gemini-3.1-flash-lite"
    enable_multimodal: bool = True
    min_image_dimension: int = 100
    chat_history_dir: str = "./data/chat_history"
    chat_history_db_filename: str = "conversations.db"
    chat_history_max_turns: int = 5
    enable_query_rewriter: bool = True

    chunking_strategy: ChunkingStrategy = ChunkingStrategy.HYBRID
    semantic_breakpoint_percentile: float = 90.0
    min_chunk_size: int = 120
    prepend_section_context: bool = True

    enable_hybrid_search: bool = True
    hybrid_vector_weight: float = 0.6
    hybrid_bm25_weight: float = 0.4
    hybrid_rrf_k: int = 60
    retrieval_candidate_multiplier: int = 4
    retrieval_vector_floor: float = 0.20

    enable_reranker: bool = True
    reranker_backend: RerankerBackend = RerankerBackend.FLASHRANK
    reranker_model: str = "ms-marco-MiniLM-L-12-v2"
    reranker_min_score: float = 0.15
    reranker_cache_dir: str = "./data/models/reranker"

    @model_validator(mode="before")
    @classmethod
    def _harmonize_settings(cls, data: Any) -> Any:
        """Harmonize user-specified environment variables and legacy aliases.

        Args:
            data: Raw input dictionary from environment or keyword arguments.

        Returns:
            Normalized dictionary matching Settings field definitions.
        """
        if not isinstance(data, dict):
            return data

        key = _resolve_api_key(data)
        data["gemini_api_key"] = key
        data["google_api_key"] = key

        inf = _resolve_model(data, "inference_model", "chat_model", "gemini-3.1-flash-lite")
        data["inference_model"] = inf
        data["chat_model"] = inf

        emb = _resolve_model(data, "embedding_model", "embed_model", "models/gemini-embedding-001")
        data["embedding_model"] = emb
        data["embed_model"] = emb

        data["inference_engine"] = _resolve_engine(data, "inference_engine")
        data["embedding_engine"] = _resolve_engine(data, "embedding_engine")

        vision_eng = data.get("vision_engine") or data.get("inference_engine")
        data["vision_engine"] = _resolve_engine({"vision_engine": vision_eng}, "vision_engine")

        v_model = _resolve_model(data, "vision_model", "vision_model", "gemini-3.1-flash-lite")
        data["vision_model"] = v_model

        if "chunking_strategy" in data and isinstance(data["chunking_strategy"], str):
            data["chunking_strategy"] = data["chunking_strategy"].strip().upper()
        if "reranker_backend" in data and isinstance(data["reranker_backend"], str):
            data["reranker_backend"] = data["reranker_backend"].strip().upper()

        return data


settings = Settings()
