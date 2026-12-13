"""Retrieval metrics. Deterministic and free: no model calls."""

from __future__ import annotations

from dataclasses import dataclass

from grounded_qa.chunking import Chunk
from grounded_qa.evals.dataset import Expected, GoldenItem
from grounded_qa.retrieval import HybridRetriever


def matches(chunk: Chunk, expected: Expected, level: str) -> bool:
    if chunk.doc_id != expected.doc_id:
        return False
    if level == "doc" or expected.section is None:
        return True
    return chunk.section.strip().lower() == expected.section.strip().lower()


def first_hit_rank(chunks: list[Chunk], expected: list[Expected], level: str) -> int | None:
    for rank, chunk in enumerate(chunks, start=1):
        if any(matches(chunk, e, level) for e in expected):
            return rank
    return None


@dataclass
class RetrievalItemResult:
    id: str
    question: str
    section_rank: int | None
    doc_rank: int | None
    retrieved: list[str]


@dataclass
class RetrievalReport:
    k: int
    items: list[RetrievalItemResult]

    def _rate(self, attr: str) -> float:
        if not self.items:
            return 0.0
        return sum(getattr(r, attr) is not None for r in self.items) / len(self.items)

    @property
    def section_hit(self) -> float:
        return self._rate("section_rank")

    @property
    def doc_hit(self) -> float:
        return self._rate("doc_rank")

    @property
    def section_mrr(self) -> float:
        if not self.items:
            return 0.0
        return sum(1 / r.section_rank for r in self.items if r.section_rank) / len(self.items)

    def metrics(self) -> dict[str, float]:
        return {
            f"section_hit@{self.k}": round(self.section_hit, 4),
            f"doc_hit@{self.k}": round(self.doc_hit, 4),
            "section_mrr": round(self.section_mrr, 4),
        }

    def misses(self) -> list[RetrievalItemResult]:
        return [r for r in self.items if r.section_rank is None]


def evaluate_retrieval(
    retriever: HybridRetriever, items: list[GoldenItem], k: int
) -> RetrievalReport:
    results = []
    for item in items:
        if not item.answerable:
            continue
        chunks = [r.chunk for r in retriever.retrieve(item.question, top_k=k)]
        results.append(
            RetrievalItemResult(
                id=item.id,
                question=item.question,
                section_rank=first_hit_rank(chunks, item.expected, "section"),
                doc_rank=first_hit_rank(chunks, item.expected, "doc"),
                retrieved=[c.chunk_id for c in chunks],
            )
        )
    return RetrievalReport(k=k, items=results)
