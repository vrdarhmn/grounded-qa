import json
from pathlib import Path

import pytest
from conftest import ROOT

from grounded_qa.chunking import chunk_corpus
from grounded_qa.corpus import load_corpus
from grounded_qa.evals.answer_eval import AnswerItemResult, AnswerReport
from grounded_qa.evals.dataset import load_golden
from grounded_qa.evals.gate import load_thresholds, markdown_report, run_gate
from grounded_qa.evals.retrieval_eval import evaluate_retrieval
from grounded_qa.retrieval import HybridRetriever

GOLDEN = ROOT / "evals" / "golden.jsonl"


def test_golden_set_is_valid() -> None:
    items = load_golden(GOLDEN)
    answerable = [i for i in items if i.answerable]
    assert len(answerable) >= 40
    assert len(items) - len(answerable) >= 10


def test_every_golden_source_exists_in_the_corpus() -> None:
    """Catches typos in section names before they show up as fake retrieval misses."""
    sections = {
        (c.doc_id, c.section.lower()) for c in chunk_corpus(load_corpus(ROOT / "data" / "peps"))
    }
    missing = [
        (item.id, e.doc_id, e.section)
        for item in load_golden(GOLDEN)
        for e in item.expected
        if (e.doc_id, (e.section or "").lower()) not in sections and e.section is not None
    ]
    assert missing == []


def test_golden_rejects_duplicate_ids(tmp_path: Path) -> None:
    row = {"id": "a", "question": "q?", "answerable": False, "expected": []}
    path = tmp_path / "g.jsonl"
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_golden(path)


def test_retrieval_eval_on_tiny_corpus(retriever: HybridRetriever, tmp_path: Path) -> None:
    rows = [
        {
            "id": "w",
            "question": "walrus top level of an expression statement",
            "answerable": True,
            "expected": [{"doc_id": "pep-9001", "section": "Exceptional cases"}],
        },
        {
            "id": "d",
            "question": "which value wins in dict union",
            "answerable": True,
            "expected": [{"doc_id": "pep-9002", "section": "Specification"}],
        },
        {"id": "u", "question": "capital of France", "answerable": False, "expected": []},
    ]
    path = tmp_path / "g.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    report = evaluate_retrieval(retriever, load_golden(path), 3)
    metrics = report.metrics()
    assert metrics["section_hit@3"] == 1.0
    assert metrics["doc_hit@3"] == 1.0
    assert len(report.items) == 2  # unanswerable questions are skipped


def _item(**kw: object) -> AnswerItemResult:
    base: dict[str, object] = dict(
        id="x",
        answerable=True,
        refused=False,
        cites_expected_doc=True,
        supported="yes",
        correct="yes",
        explanation="",
        answer="a",
        input_tokens=100,
        output_tokens=10,
        latency_s=1.0,
    )
    base.update(kw)
    return AnswerItemResult(**base)  # type: ignore[arg-type]


def test_answer_metrics() -> None:
    report = AnswerReport(
        [
            _item(),
            _item(correct="partly", supported="partly", cites_expected_doc=False, latency_s=3.0),
            _item(refused=True, supported=None, correct=None, cites_expected_doc=False),
            _item(answerable=False, refused=True, supported=None, correct=None),
            _item(answerable=False, refused=False, supported="no", correct="no"),
        ]
    )
    m = report.metrics()
    assert m["answer_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["correctness"] == pytest.approx(0.5, abs=1e-4)
    assert m["groundedness"] == pytest.approx(0.5, abs=1e-4)
    assert m["cites_expected_doc"] == 0.5
    assert m["refusal_accuracy"] == 0.5
    assert m["latency_p95_s"] == 3.0


def test_gate_passes_and_fails(tmp_path: Path) -> None:
    path = tmp_path / "t.toml"
    path.write_text('[retrieval.min]\n"doc_hit@6" = 0.9\n[retrieval.max]\nsection_mrr = 2.0\n')
    thresholds = load_thresholds(path)
    ok = run_gate("retrieval", {"doc_hit@6": 0.95, "section_mrr": 0.7}, thresholds)
    assert all(c.passed for c in ok)
    bad = run_gate("retrieval", {"doc_hit@6": 0.5, "section_mrr": 0.7}, thresholds)
    assert [c.metric for c in bad if not c.passed] == ["doc_hit@6"]
    assert "FAIL" in markdown_report("t", {"doc_hit@6": 0.5}, bad)


def test_gate_flags_unknown_metric(tmp_path: Path) -> None:
    path = tmp_path / "t.toml"
    path.write_text('[retrieval.min]\n"typo_metric" = 0.9\n')
    with pytest.raises(KeyError):
        run_gate("retrieval", {"doc_hit@6": 1.0}, load_thresholds(path))


def test_repo_thresholds_cover_both_suites() -> None:
    thresholds = load_thresholds(ROOT / "evals" / "thresholds.toml")
    assert {"retrieval", "answer"} <= set(thresholds)


def _judge_returning(stop_reason: str, parsed: object) -> object:
    from types import SimpleNamespace

    from grounded_qa.evals.answer_eval import Judge

    response = SimpleNamespace(stop_reason=stop_reason, parsed_output=parsed)
    client = SimpleNamespace(messages=SimpleNamespace(parse=lambda **_: response))
    return Judge(client, "test-model")


@pytest.mark.parametrize("stop", ["max_tokens", "refusal", "schema_enforcement_failed"])
def test_judge_rejects_replies_that_did_not_finish(stop: str) -> None:
    from grounded_qa.answer import Answer
    from grounded_qa.evals.answer_eval import JudgeError, Verdict
    from grounded_qa.evals.dataset import GoldenItem

    partial = Verdict(supported="yes", correct="yes", explanation="cut off")
    judge = _judge_returning(stop, partial)
    item = GoldenItem(id="q1", question="Why?", answerable=True)
    with pytest.raises(JudgeError, match=stop):
        judge.grade(item, Answer("Why?", "Because.", [], False, []))  # type: ignore[attr-defined]


def test_one_failed_item_is_recorded_and_fails_the_gate(tmp_path: Path) -> None:
    from grounded_qa.answer import Answer
    from grounded_qa.evals.answer_eval import Verdict, evaluate_answers
    from grounded_qa.evals.dataset import GoldenItem

    class FlakyAnswerer:
        def ask(self, question: str) -> Answer:
            if question == "boom":
                raise ConnectionError("network down")
            return Answer(question, "An answer.", [], False, [], latency_s=0.5)

    judge = _judge_returning("end_turn", Verdict(supported="yes", correct="yes", explanation="ok"))
    items = [
        GoldenItem(id="ok", question="fine?", answerable=True),
        GoldenItem(id="bad", question="boom", answerable=True),
    ]
    report = evaluate_answers(FlakyAnswerer(), judge, items, workers=2)  # type: ignore[arg-type]

    [failed] = report.errors()
    assert failed.id == "bad" and failed.error == "ConnectionError: network down"
    metrics = report.metrics()
    assert metrics["correctness"] == 1.0  # the failed item is not scored as an answer
    assert metrics["error_rate"] == 0.5
    checks = run_gate("answer", metrics, load_thresholds(ROOT / "evals" / "thresholds.toml"))
    [error_check] = [c for c in checks if c.metric == "error_rate"]
    assert not error_check.passed
