"""Postgres + pgvector backend. Runs only when GQA_TEST_DATABASE_URL is set (CI sets it)."""

import os

import pytest

from grounded_qa.chunking import chunk_corpus
from grounded_qa.corpus import load_corpus
from grounded_qa.embeddings import HashingEmbedder
from grounded_qa.store import searchable_text

pytestmark = pytest.mark.pg

URL = os.environ.get("GQA_TEST_DATABASE_URL")


@pytest.fixture
def pg(corpus_dir):  # type: ignore[no-untyped-def]
    if not URL:
        pytest.skip("GQA_TEST_DATABASE_URL not set")
    from grounded_qa.pgstore import PgVectorStore

    store = PgVectorStore(URL)
    store.reset()
    chunks = chunk_corpus(load_corpus(corpus_dir))
    emb = HashingEmbedder()
    store.add(chunks, emb.embed([searchable_text(c) for c in chunks], "document"), emb.name)
    yield store
    store.reset()


def test_counts_and_embedder_name(pg) -> None:  # type: ignore[no-untyped-def]
    assert pg.count() > 0
    assert pg.embedder_name == "hashing-256"


def test_lexical_search(pg) -> None:  # type: ignore[no-untyped-def]
    hits = pg.lexical_search("which value wins in a dict union", 3)
    assert hits[0][0].doc_id == "pep-9002"


def test_lexical_search_handles_underscores_and_stopwords(pg) -> None:  # type: ignore[no-untyped-def]
    assert pg.lexical_search("__init__ walrus_operator", 3)
    assert pg.lexical_search("the of and", 3) == []


def test_vector_search(pg) -> None:  # type: ignore[no-untyped-def]
    q = HashingEmbedder().embed(["walrus top level expression statement"], "query")[0]
    hits = pg.vector_search(q, 3)
    assert hits[0][0].doc_id == "pep-9001"


def test_refuses_to_mix_embedders(pg) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        pg.add([], None, "other")
