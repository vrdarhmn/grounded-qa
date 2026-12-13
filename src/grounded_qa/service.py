"""Wire the pieces together from settings."""

from __future__ import annotations

from typing import Any

from grounded_qa.answer import Answerer
from grounded_qa.chunking import chunk_corpus
from grounded_qa.config import Settings
from grounded_qa.corpus import load_corpus
from grounded_qa.embeddings import make_embedder
from grounded_qa.retrieval import HybridRetriever, Reranker, VoyageReranker
from grounded_qa.store import MemoryStore, Store, searchable_text


def open_store(settings: Settings) -> Store:
    if settings.store == "postgres":
        from grounded_qa.pgstore import PgVectorStore

        return PgVectorStore(settings.database_url)
    return MemoryStore.load(settings.index_dir)


def ingest(settings: Settings) -> dict[str, Any]:
    """Load, chunk, embed and index the corpus, replacing any existing index."""
    docs = load_corpus(settings.corpus_dir)
    chunks = chunk_corpus(docs, settings.chunk_max_chars, settings.chunk_overlap_chars)
    embedder = make_embedder(settings)
    vectors = embedder.embed([searchable_text(c) for c in chunks], "document") if embedder else None
    name = embedder.name if embedder else None
    if settings.store == "postgres":
        from grounded_qa.pgstore import PgVectorStore

        pg = PgVectorStore(settings.database_url)
        pg.reset()
        pg.add(chunks, vectors, name)
    else:
        mem = MemoryStore()
        mem.add(chunks, vectors, name)
        mem.save(settings.index_dir)
    return {"documents": len(docs), "chunks": len(chunks), "embedder": name or "none"}


def build_retriever(settings: Settings, store: Store | None = None) -> HybridRetriever:
    store = store or open_store(settings)
    embedder = make_embedder(settings) if store.embedder_name else None
    reranker: Reranker | None = (
        VoyageReranker(settings.voyage_rerank_model) if settings.reranker == "voyage" else None
    )
    return HybridRetriever(store, embedder, settings, reranker)


def build_answerer(settings: Settings, client: Any | None = None) -> Answerer:
    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    return Answerer(build_retriever(settings), client, settings)
