"""Golden question set: questions, where the answer lives, and a reference answer."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Expected:
    doc_id: str
    section: str | None = None  # heading text; None means any section of the document


@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    answerable: bool
    expected: list[Expected] = field(default_factory=list)
    reference: str = ""
    tags: list[str] = field(default_factory=list)


def load_golden(path: Path) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    ids: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        item = GoldenItem(
            id=raw["id"],
            question=raw["question"],
            answerable=raw.get("answerable", True),
            expected=[Expected(**e) for e in raw.get("expected", [])],
            reference=raw.get("reference", ""),
            tags=raw.get("tags", []),
        )
        if item.id in ids:
            raise ValueError(f"{path}:{line_no}: duplicate id {item.id}")
        if item.answerable and not item.expected:
            raise ValueError(f"{path}:{line_no}: answerable item {item.id} has no expected source")
        ids.add(item.id)
        items.append(item)
    return items
