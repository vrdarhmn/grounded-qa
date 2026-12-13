import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from grounded_qa.cli import app

runner = CliRunner()


@pytest.fixture
def env(corpus_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GQA_CORPUS_DIR", str(corpus_dir))
    monkeypatch.setenv("GQA_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("GQA_EMBEDDER", "hashing")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    return tmp_path


def _golden(path: Path, section: str) -> Path:
    row = {
        "id": "w",
        "question": "walrus at the top level of an expression statement",
        "answerable": True,
        "expected": [{"doc_id": "pep-9001", "section": section}],
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


def _thresholds(path: Path) -> Path:
    path.write_text('[retrieval.min]\n"section_hit@6" = 1.0\n', encoding="utf-8")
    return path


def test_ingest_then_search(env: Path) -> None:
    result = runner.invoke(app, ["ingest"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["embedder"] == "hashing-256"
    result = runner.invoke(app, ["search", "dict union", "--k", "1"])
    assert result.exit_code == 0
    assert "pep-9002#" in result.output


def test_eval_gate_passes_and_writes_summary(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    summary = env / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    runner.invoke(app, ["ingest"])
    args = [
        "eval",
        "--golden",
        str(_golden(env / "g.jsonl", "Exceptional cases")),
        "--thresholds",
        str(_thresholds(env / "t.toml")),
        "--gate",
        "--out",
        str(env / "out.json"),
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "section_hit@6" in summary.read_text()
    assert json.loads((env / "out.json").read_text())["metrics"]["section_hit@6"] == 1.0


def test_eval_gate_fails_when_below_threshold(env: Path) -> None:
    runner.invoke(app, ["ingest"])
    args = [
        "eval",
        "--golden",
        str(_golden(env / "g.jsonl", "A section that does not exist")),
        "--thresholds",
        str(_thresholds(env / "t.toml")),
        "--gate",
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "miss w:" in result.output


def test_search_without_index_explains_what_to_do(env: Path) -> None:
    result = runner.invoke(app, ["search", "anything"])
    assert result.exit_code != 0
    assert "gqa ingest" in str(result.exception)
