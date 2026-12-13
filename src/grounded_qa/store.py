"""Chunk storage with lexical and vector search.

Two backends share one interface:
- MemoryStore: BM25 + NumPy, saved as files. No services needed.
- PgVectorStore (grounded_qa.pgstore): Postgres full-text search + pgvector.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from grounded_qa.bm25 import BM25
from grounded_qa.chunking import Chunk
from grounded_qa.embeddings import Matrix

Hit = tuple[Chunk, float]


def searchable_text(chunk: Chunk) -> str:
    """What lexical search indexes: title and heading add strong signal."""
    return f"{chunk.doc_title}\n{chunk.section}\n{chunk.text}"


class Store(Protocol):
    embedder_name: str | None

    def add(
        self, chunks: list[Chunk], vectors: Matrix | None, embedder_name: str | None
    ) -> None: ...

    def lexical_search(self, query: str, k: int) -> list[Hit]: ...

    def vector_search(self, vector: Matrix, k: int) -> list[Hit]: ...

    def count(self) -> int: ...


class MemoryStore:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.vectors: Matrix | None = None
        self.embedder_name: str | None = None
        self._bm25: BM25 | None = None

    def add(self, chunks: list[Chunk], vectors: Matrix | None, embedder_name: str | None) -> None:
        if vectors is not None and len(vectors) != len(chunks):
            raise ValueError("vectors and chunks differ in length")
        if self.chunks and embedder_name != self.embedder_name:
            raise ValueError("cannot mix embedders in one index; rebuild it")
        self.chunks.extend(chunks)
        self.embedder_name = embedder_name
        if vectors is not None:
            self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
        self._bm25 = None

    def _index(self) -> BM25:
        if self._bm25 is None:
            self._bm25 = BM25([searchable_text(c) for c in self.chunks])
        return self._bm25

    def lexical_search(self, query: str, k: int) -> list[Hit]:
        return [(self.chunks[i], s) for i, s in self._index().top(query, k)]

    def vector_search(self, vector: Matrix, k: int) -> list[Hit]:
        if self.vectors is None:
            return []
        sims = self.vectors @ vector.reshape(-1)
        order = np.argsort(-sims)[:k]
        return [(self.chunks[int(i)], float(sims[int(i)])) for i in order]

    def count(self) -> int:
        return len(self.chunks)

    # Persistence -------------------------------------------------------

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
        meta = {"embedder": self.embedder_name, "count": len(self.chunks)}
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        vec_path = folder / "vectors.npy"
        if self.vectors is not None:
            np.save(vec_path, self.vectors)
        elif vec_path.exists():
            vec_path.unlink()

    @classmethod
    def load(cls, folder: Path) -> MemoryStore:
        if not (folder / "chunks.jsonl").exists():
            raise FileNotFoundError(f"No index in {folder}. Run `gqa ingest` first.")
        store = cls()
        with (folder / "chunks.jsonl").open(encoding="utf-8") as f:
            store.chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        store.embedder_name = meta.get("embedder")
        vec_path = folder / "vectors.npy"
        store.vectors = np.load(vec_path) if vec_path.exists() else None
        return store
