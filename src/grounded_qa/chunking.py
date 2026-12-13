"""Split documents into section-aware chunks.

Chunks never cross a section heading, so every citation points at one
section. Long sections are packed paragraph by paragraph up to a size limit,
with a small overlap so a sentence near a boundary is findable from both sides.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from grounded_qa.corpus import Document

_RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    text: str
    url: str | None

    @property
    def source(self) -> str:
        """Stable identifier shown to the model and returned in citations."""
        return self.url or f"doc://{self.doc_id}#{slugify(self.section)}"


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "section"


def split_sections(text: str) -> list[tuple[str, str]]:
    """Return (heading, body) pairs. Text before the first heading is 'Introduction'."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        md = _MD_HEADING.match(line)
        is_rst_heading = (
            line.strip()
            and not line.startswith((" ", "\t"))
            and _RST_UNDERLINE.match(nxt)
            and len(nxt.strip()) >= len(line.strip())
        )
        if is_rst_heading:
            sections.append((line.strip(), []))
            i += 2
            continue
        if md:
            sections.append((md.group(2).strip(), []))
            i += 1
            continue
        sections[-1][1].append(line)
        i += 1
    result = []
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if body:
            result.append((heading, body))
    return result


def _paragraphs(body: str) -> list[str]:
    return [p.strip("\n") for p in re.split(r"\n\s*\n", body) if p.strip()]


def _hard_split(paragraph: str, max_chars: int) -> list[str]:
    """Split one oversized paragraph on line breaks, then on raw length."""
    pieces: list[str] = []
    current = ""
    for line in paragraph.splitlines():
        while len(line) > max_chars:
            pieces.append(line[:max_chars])
            line = line[max_chars:]
        if current and len(current) + len(line) + 1 > max_chars:
            pieces.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        pieces.append(current)
    return pieces


def pack_paragraphs(body: str, max_chars: int, overlap_chars: int) -> list[str]:
    paragraphs: list[str] = []
    for para in _paragraphs(body):
        paragraphs.extend(_hard_split(para, max_chars) if len(para) > max_chars else [para])

    chunks: list[str] = []
    current: list[str] = []
    for para in paragraphs:
        size = sum(len(p) + 2 for p in current)
        if current and size + len(para) > max_chars:
            chunks.append("\n\n".join(current))
            # Carry trailing paragraphs forward as overlap.
            carry: list[str] = []
            carried = 0
            for prev in reversed(current):
                if carried + len(prev) > overlap_chars:
                    break
                carry.insert(0, prev)
                carried += len(prev)
            current = carry
        current.append(para)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_document(doc: Document, max_chars: int = 1800, overlap_chars: int = 200) -> list[Chunk]:
    chunks: list[Chunk] = []
    used_ids: set[str] = set()
    for heading, body in split_sections(doc.text):
        anchor = slugify(heading)
        url = f"{doc.url}#{anchor}" if doc.url else None
        for n, text in enumerate(pack_paragraphs(body, max_chars, overlap_chars)):
            chunk_id = f"{doc.doc_id}#{anchor}-{n}"
            suffix = 1
            while chunk_id in used_ids:  # repeated headings inside one document
                suffix += 1
                chunk_id = f"{doc.doc_id}#{anchor}-{n}-{suffix}"
            used_ids.add(chunk_id)
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    section=heading,
                    text=text,
                    url=url,
                )
            )
    return chunks


def chunk_corpus(
    docs: list[Document], max_chars: int = 1800, overlap_chars: int = 200
) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, max_chars, overlap_chars)]
