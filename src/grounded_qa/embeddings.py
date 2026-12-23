"""Text embedders behind one small interface."""

from __future__ import annotations

import hashlib
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from grounded_qa.bm25 import tokenize
from grounded_qa.config import Settings

InputType = Literal["query", "document"]
Matrix = npt.NDArray[np.float32]


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str], input_type: InputType) -> Matrix: ...


def _normalize(m: Matrix) -> Matrix:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    # Annotated so mypy checks the type the same way on every numpy version:
    # numpy 2.4 (the newest for Python 3.11) types this division as Any.
    out: Matrix = (m / norms).astype(np.float32)
    return out


class HashingEmbedder:
    """Feature-hashed bag of words. Offline and deterministic; for tests and demos only."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def embed(self, texts: list[str], input_type: InputType) -> Matrix:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return _normalize(out)


class VoyageEmbedder:
    """Voyage AI embeddings (needs VOYAGE_API_KEY)."""

    def __init__(self, model: str, batch_size: int = 128) -> None:
        import voyageai

        self._client = voyageai.Client()
        self.name = f"voyage:{model}"
        self.model = model
        self.batch_size = batch_size
        self.dim = 1024

    def embed(self, texts: list[str], input_type: InputType) -> Matrix:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            result = self._client.embed(batch, model=self.model, input_type=input_type)
            vectors.extend(result.embeddings)
        m = np.asarray(vectors, dtype=np.float32).reshape(len(texts), -1)
        self.dim = m.shape[1] if len(texts) else self.dim
        return _normalize(m)


class FastEmbedEmbedder:
    """Local ONNX embeddings via fastembed (downloads the model on first use)."""

    def __init__(self, model: str) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model)
        self.name = f"fastembed:{model}"
        probe = next(iter(self._model.embed(["probe"])))
        self.dim = int(len(probe))

    def embed(self, texts: list[str], input_type: InputType) -> Matrix:
        if input_type == "query":
            vectors = list(self._model.query_embed(texts))
        else:
            vectors = list(self._model.passage_embed(texts))
        return _normalize(np.asarray(vectors, dtype=np.float32).reshape(len(texts), -1))


def make_embedder(settings: Settings) -> Embedder | None:
    if settings.embedder == "none":
        return None
    if settings.embedder == "hashing":
        return HashingEmbedder()
    if settings.embedder == "voyage":
        return VoyageEmbedder(settings.voyage_model)
    return FastEmbedEmbedder(settings.fastembed_model)
