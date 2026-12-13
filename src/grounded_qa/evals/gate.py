"""Compare metrics with thresholds and write a Markdown report."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Check:
    suite: str
    metric: str
    value: float
    threshold: float
    direction: str  # "min" or "max"

    @property
    def passed(self) -> bool:
        return (
            self.value >= self.threshold
            if self.direction == "min"
            else self.value <= self.threshold
        )


def load_thresholds(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    with path.open("rb") as f:
        data = tomllib.load(f)
    return data  # {suite: {"min": {...}, "max": {...}}}


def run_gate(
    suite: str, metrics: dict[str, float], thresholds: dict[str, dict[str, dict[str, float]]]
) -> list[Check]:
    checks: list[Check] = []
    for direction in ("min", "max"):
        for metric, threshold in thresholds.get(suite, {}).get(direction, {}).items():
            if metric not in metrics:
                raise KeyError(f"Threshold names unknown metric {suite}.{metric}")
            checks.append(Check(suite, metric, metrics[metric], float(threshold), direction))
    return checks


def markdown_report(title: str, metrics: dict[str, float], checks: list[Check]) -> str:
    by_metric = {c.metric: c for c in checks}
    lines = [
        f"### {title}",
        "",
        "| Metric | Value | Threshold | Result |",
        "| --- | --- | --- | --- |",
    ]
    for name, value in metrics.items():
        check = by_metric.get(name)
        if check:
            sign = "≥" if check.direction == "min" else "≤"
            result = "pass" if check.passed else "**FAIL**"
            lines.append(f"| {name} | {value} | {sign} {check.threshold} | {result} |")
        else:
            lines.append(f"| {name} | {value} | | |")
    return "\n".join(lines) + "\n"
