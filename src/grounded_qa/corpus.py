"""Load source documents from a folder.

Supports reStructuredText (with PEP-style headers), Markdown and plain text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_SUFFIXES = {".rst", ".md", ".markdown", ".txt"}

_HEADER_LINE = re.compile(r"^([A-Za-z][A-Za-z\-]*):\s*(.*)$")


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    url: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)


def _parse_pep_header(raw: str) -> tuple[dict[str, str], str]:
    """Split a PEP-style 'Key: value' header block from the body.

    Returns an empty header if the file doesn't start with one.
    """
    lines = raw.splitlines()
    header: dict[str, str] = {}
    last_key: str | None = None
    i = 0
    for i, line in enumerate(lines):  # noqa: B007 (i is used after the loop)
        if not line.strip():
            break
        match = _HEADER_LINE.match(line)
        if match:
            last_key = match.group(1)
            header[last_key] = match.group(2).strip()
        elif line.startswith((" ", "\t")) and last_key:
            header[last_key] += " " + line.strip()
        else:
            return {}, raw
    if "PEP" not in header or "Title" not in header:
        return {}, raw
    return header, "\n".join(lines[i + 1 :])


def load_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".rst":
        header, body = _parse_pep_header(raw)
        if header:
            number = int(header["PEP"])
            return Document(
                doc_id=f"pep-{number:04d}",
                title=f"PEP {number} – {header['Title']}",
                text=body,
                url=f"https://peps.python.org/pep-{number:04d}/",
                metadata={k: v for k, v in header.items() if k in {"Status", "Type", "Created"}},
            )
    if suffix in {".md", ".markdown"}:
        match = re.search(r"^#\s+(.+)$", raw, flags=re.MULTILINE)
        title = match.group(1).strip() if match else path.stem
        return Document(doc_id=path.stem, title=title, text=raw)
    return Document(doc_id=path.stem, title=path.stem.replace("-", " ").replace("_", " "), text=raw)


def load_corpus(folder: Path) -> list[Document]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Corpus folder not found: {folder}")
    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
    docs = [load_document(p) for p in paths]
    seen: set[str] = set()
    for doc in docs:
        if doc.doc_id in seen:
            raise ValueError(f"Two documents share the id {doc.doc_id!r}; rename one file.")
        seen.add(doc.doc_id)
    return docs
