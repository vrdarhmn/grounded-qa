from pathlib import Path

import numpy as np
import pytest

from grounded_qa.bm25 import BM25, tokenize
from grounded_qa.chunking import Chunk
from grounded_qa.config import Settings
from grounded_qa.embeddings import HashingEmbedder
from grounded_qa.retrieval import HybridRetriever, reciprocal_rank_fusion
from grounded_qa.store import MemoryStore


def _chunk(cid: str) -> Chunk:
    return Chunk(cid, cid.split("#")[0], "T", "S", f"text {cid}", None)


def test_tokenize_drops_stopwords_and_punctuation() -> None:
    assert tokenize("What is the Walrus operator?") == ["walrus", "operator"]


def test_bm25_ranks_matching_doc_first() -> None:
    bm = BM25(["walrus operator", "dict union", "walrus walrus scope"])
    top = bm.top("walrus scope", 2)
    assert top[0][0] == 2


def test_rrf_rewards_agreement() -> None:
    a, b, c = _chunk("a#x-0"), _chunk("b#x-0"), _chunk("c#x-0")
    fused = reciprocal_rank_fusion(
        {"lexical": [(a, 9.0), (b, 5.0)], "dense": [(b, 0.9), (c, 0.8)]}, 60
    )
    assert fused[0].chunk.chunk_id == "b#x-0"
    assert fused[0].ranks == {"lexical": 2, "dense": 1}


def test_hybrid_finds_the_right_section(retriever: HybridRetriever) -> None:
    results = retriever.retrieve("can the walrus be used at the top level of a statement")
    assert results[0].chunk.chunk_id == "pep-9001#exceptional-cases-0"
    assert set(results[0].ranks) == {"lexical", "dense"}


def test_hashing_embedder_is_normalized() -> None:
    v = HashingEmbedder().embed(["hello world", "dict union"], "document")
    assert v.shape == (2, 256)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)


def test_store_round_trip(store: MemoryStore, tmp_path: Path) -> None:
    store.save(tmp_path / "idx")
    loaded = MemoryStore.load(tmp_path / "idx")
    assert loaded.count() == store.count()
    assert loaded.embedder_name == "hashing-256"
    assert loaded.lexical_search("dict union", 1)[0][0].doc_id == "pep-9002"


def test_store_refuses_to_mix_embedders(store: MemoryStore) -> None:
    with pytest.raises(ValueError):
        store.add([_chunk("z#x-0")], None, None)


def test_retriever_rejects_mismatched_embedder(store: MemoryStore, settings: Settings) -> None:
    other = HashingEmbedder(dim=64)
    with pytest.raises(ValueError, match="Rebuild the index"):
        HybridRetriever(store, other, settings)
