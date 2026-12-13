"""Hybrid retrieval: lexical + dense, fused with Reciprocal Rank Fusion, optionally reranked."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from grounded_qa.chunking import Chunk
from grounded_qa.config import Settings
from grounded_qa.embeddings import Embedder
from grounded_qa.store import Hit, Store, searchable_text


@dataclass(frozen=True)
class Retrieved:
    chunk: Chunk
    score: float
    # Rank (1-based) in each retriever that found it, for debugging and evals.
    ranks: dict[str, int] = field(default_factory=dict)


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str], top_k: int) -> list[tuple[int, float]]: ...


class VoyageReranker:
    def __init__(self, model: str) -> None:
        import voyageai

        self._client = voyageai.Client()
        self.model = model

    def rerank(self, query: str, documents: list[str], top_k: int) -> list[tuple[int, float]]:
        result = self._client.rerank(query, documents, model=self.model, top_k=top_k)
        return [(r.index, float(r.relevance_score)) for r in result.results]


def reciprocal_rank_fusion(result_lists: dict[str, list[Hit]], k: int) -> list[Retrieved]:
    """Merge ranked lists. Each list adds 1 / (k + rank) for every chunk it contains."""
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    chunks: dict[str, Chunk] = {}
    for name, hits in result_lists.items():
        for rank, (chunk, _score) in enumerate(hits, start=1):
            cid = chunk.chunk_id
            chunks[cid] = chunk
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(cid, {})[name] = rank
    order = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [Retrieved(chunks[cid], scores[cid], ranks[cid]) for cid in order]


class HybridRetriever:
    def __init__(
        self,
        store: Store,
        embedder: Embedder | None,
        settings: Settings,
        reranker: Reranker | None = None,
    ) -> None:
        if embedder is not None and store.embedder_name not in (None, embedder.name):
            raise ValueError(
                f"Index was built with {store.embedder_name!r} but the query embedder is "
                f"{embedder.name!r}. Rebuild the index or change GQA_EMBEDDER."
            )
        self.store = store
        self.embedder = embedder if store.embedder_name else None
        self.settings = settings
        self.reranker = reranker

    def retrieve(self, query: str, top_k: int | None = None) -> list[Retrieved]:
        k = top_k or self.settings.top_k
        n = self.settings.candidates_per_retriever
        lists: dict[str, list[Hit]] = {"lexical": self.store.lexical_search(query, n)}
        if self.embedder is not None:
            qv = self.embedder.embed([query], "query")[0]
            lists["dense"] = self.store.vector_search(qv, n)
        fused = reciprocal_rank_fusion(lists, self.settings.rrf_k)
        if self.reranker is not None and fused:
            pool = fused[: max(k * 3, 20)]
            order = self.reranker.rerank(query, [searchable_text(r.chunk) for r in pool], k)
            return [
                Retrieved(pool[i].chunk, score, {**pool[i].ranks, "rerank": pos})
                for pos, (i, score) in enumerate(order, start=1)
            ]
        return fused[:k]
