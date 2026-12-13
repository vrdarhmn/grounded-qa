from pathlib import Path

import pytest

from grounded_qa.chunking import chunk_document, pack_paragraphs, slugify, split_sections
from grounded_qa.corpus import Document, load_corpus, load_document


def test_pep_header_becomes_id_title_and_url(corpus_dir: Path) -> None:
    doc = load_document(corpus_dir / "pep-9001.rst")
    assert doc.doc_id == "pep-9001"
    assert doc.title == "PEP 9001 – Walrus Things"
    assert doc.url == "https://peps.python.org/pep-9001/"
    assert "Author:" not in doc.text


def test_load_corpus_reads_rst_and_markdown(corpus_dir: Path) -> None:
    ids = {d.doc_id for d in load_corpus(corpus_dir)}
    assert {"pep-9001", "pep-9002"} <= ids
    assert len(ids) == 3


def test_split_sections_handles_rst_and_markdown() -> None:
    rst = "Intro text.\n\nFirst\n=====\n\nBody one.\n\nSecond\n------\n\nBody two.\n"
    assert [h for h, _ in split_sections(rst)] == ["Introduction", "First", "Second"]
    md = "# Title\n\nText.\n\n## Part\n\nMore.\n"
    assert [h for h, _ in split_sections(md)][-2:] == ["Title", "Part"]


def test_chunk_ids_anchor_to_sections(corpus_dir: Path) -> None:
    chunks = chunk_document(load_document(corpus_dir / "pep-9001.rst"))
    ids = [c.chunk_id for c in chunks]
    assert "pep-9001#exceptional-cases-0" in ids
    exc = next(c for c in chunks if c.section == "Exceptional cases")
    assert exc.url == "https://peps.python.org/pep-9001/#exceptional-cases"
    assert exc.source == exc.url


def test_chunk_without_url_gets_doc_source() -> None:
    doc = Document(doc_id="notes", title="Notes", text="Heading\n=======\n\nHello.\n")
    (chunk,) = [c for c in chunk_document(doc) if c.section == "Heading"]
    assert chunk.source == "doc://notes#heading"


def test_pack_paragraphs_respects_limit_and_overlaps() -> None:
    paras = [f"Paragraph {i} " + "word " * 20 for i in range(10)]
    pieces = pack_paragraphs("\n\n".join(paras), max_chars=600, overlap_chars=150)
    assert len(pieces) > 1
    assert all(len(p) <= 600 for p in pieces)
    # Each piece after the first starts with text carried over from the one before.
    assert pieces[1].split("\n\n")[0] in pieces[0]


@pytest.mark.parametrize(
    ("text", "slug"), [("Tabs or Spaces?", "tabs-or-spaces"), ('Why "async def"', "why-async-def")]
)
def test_slugify(text: str, slug: str) -> None:
    assert slugify(text) == slug
