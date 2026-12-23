"""Runtime settings, read from environment variables prefixed with GQA_."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GQA_", env_file=".env", extra="ignore")

    # Where documents come from and where the local index is written.
    corpus_dir: Path = Path("data/peps")
    index_dir: Path = Path(".index")

    # Storage: "memory" keeps the index in files under index_dir;
    # "postgres" uses Postgres full-text search plus pgvector.
    store: Literal["memory", "postgres"] = "memory"
    database_url: str = "postgresql://postgres:postgres@localhost:5432/grounded_qa"

    # Dense embeddings: "none" runs lexical search only, "hashing" is a tiny
    # offline embedder for tests, "voyage" and "fastembed" are real models.
    embedder: Literal["none", "hashing", "voyage", "fastembed"] = "none"
    voyage_model: str = "voyage-4-lite"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"

    # Optional cross-encoder reranking of the fused candidates.
    reranker: Literal["none", "voyage"] = "none"
    voyage_rerank_model: str = "rerank-3-lite"

    # Chunking.
    chunk_max_chars: int = 1800
    chunk_overlap_chars: int = 200

    # Retrieval.
    top_k: int = 6
    candidates_per_retriever: int = 25
    rrf_k: int = 60

    # Generation. The model is configurable; set GQA_MODEL to change it.
    model: str = "claude-sonnet-5-5"
    judge_model: str = "claude-sonnet-5-5"
    effort: Literal["low", "medium", "high"] = "medium"
    max_tokens: int = 4000
    refusal_fallback: bool = True

    # HTTP API. Every /ask call costs money and the Docker image listens on 0.0.0.0, so set
    # GQA_API_KEY on any server others can reach: /ask and /search then need
    # "Authorization: Bearer <key>". max_concurrent_asks caps model calls in flight.
    api_key: SecretStr | None = None
    max_concurrent_asks: int = Field(default=4, ge=1)


def get_settings() -> Settings:
    return Settings()
