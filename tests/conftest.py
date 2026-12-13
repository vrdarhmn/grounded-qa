"""Shared fixtures: a tiny corpus, a hashing embedder and a fake Claude client.

Nothing here calls a real API, so the suite runs offline and for free.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from grounded_qa.chunking import chunk_corpus
from grounded_qa.config import Settings
from grounded_qa.corpus import load_corpus
from grounded_qa.embeddings import HashingEmbedder
from grounded_qa.retrieval import HybridRetriever
from grounded_qa.store import MemoryStore, searchable_text

ROOT = Path(__file__).resolve().parents[1]

PEP_A = """PEP: 9001
Title: Walrus Things
Author: Test Author
Status: Final

Abstract
========

This PEP adds the walrus operator for assignment expressions.

Exceptional cases
=================

Unparenthesized assignment expressions are prohibited at the top level
of an expression statement.

Scope of the target
===================

An assignment expression inside a comprehension binds the target in the
containing scope.
"""

PEP_B = """PEP: 9002
Title: Dict Merging
Author: Test Author
Status: Final

Specification
=============

Dict union returns a new dict. If a key appears in both operands the
value from the right-hand operand wins.

Rejected Ideas
--------------

Using the plus operator was rejected.
"""


@pytest.fixture
def corpus_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "pep-9001.rst").write_text(PEP_A, encoding="utf-8")
    (folder / "pep-9002.rst").write_text(PEP_B, encoding="utf-8")
    (folder / "notes.md").write_text(
        "# Team notes\n\nIntro line.\n\n## Deploys\n\nWe deploy on Tuesdays.\n", encoding="utf-8"
    )
    return folder


@pytest.fixture
def settings(corpus_dir: Path, tmp_path: Path) -> Settings:
    return Settings(
        corpus_dir=corpus_dir,
        index_dir=tmp_path / "index",
        embedder="hashing",
        top_k=3,
        _env_file=None,  # type: ignore[call-arg]
    )


@pytest.fixture
def store(corpus_dir: Path) -> MemoryStore:
    chunks = chunk_corpus(load_corpus(corpus_dir))
    embedder = HashingEmbedder()
    s = MemoryStore()
    s.add(chunks, embedder.embed([searchable_text(c) for c in chunks], "document"), embedder.name)
    return s


@pytest.fixture
def retriever(store: MemoryStore, settings: Settings) -> HybridRetriever:
    return HybridRetriever(store, HashingEmbedder(), settings)


def text_block(text: str, citations: list[dict[str, Any]] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        type="text",
        text=text,
        citations=[SimpleNamespace(type="search_result_location", **c) for c in citations or []],
    )


def fake_response(blocks: list[SimpleNamespace], stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=blocks,
        stop_reason=stop_reason,
        model="test-model",
        usage=SimpleNamespace(input_tokens=120, output_tokens=30),
    )


class FakeMessages:
    def __init__(self, response: SimpleNamespace) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return self.response


class FakeClient:
    """Stands in for anthropic.Anthropic: records requests, returns a canned response."""

    def __init__(self, response: SimpleNamespace) -> None:
        self.messages = FakeMessages(response)
        self.beta = SimpleNamespace(messages=FakeMessages(response))


@pytest.fixture
def cited_response() -> SimpleNamespace:
    return fake_response(
        [
            text_block("The walrus operator can't be used bare as a statement"),
            text_block(
                "; it must be parenthesized there.",
                [
                    {
                        "search_result_index": 0,
                        "cited_text": "Unparenthesized assignment expressions are prohibited",
                        "title": "PEP 9001 – Walrus Things § Exceptional cases",
                        "source": "https://peps.python.org/pep-9001/#exceptional-cases",
                        "start_block_index": 0,
                        "end_block_index": 0,
                    }
                ],
            ),
        ]
    )
