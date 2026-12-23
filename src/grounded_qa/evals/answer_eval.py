"""End-to-end answer metrics. Calls the model, so it needs an API key and costs money."""

from __future__ import annotations

import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from grounded_qa.answer import Answer, Answerer
from grounded_qa.evals.dataset import GoldenItem

Grade = Literal["yes", "partly", "no"]
_POINTS = {"yes": 1.0, "partly": 0.5, "no": 0.0}

JUDGE_PROMPT = """You grade one answer from a question-answering system that must answer only
from the sources it was given.

<question>{question}</question>
<reference_answer>{reference}</reference_answer>
<sources>
{sources}
</sources>
<answer>
{answer}
</answer>

Grade two things:
1. supported: is every factual claim in the answer stated in the sources?
   "yes" if all are, "partly" if most are but some are not, "no" if key claims are not.
2. correct: does the answer agree with the reference answer on the points the question asks?
   "yes", "partly" (incomplete or partly wrong) or "no".
Judge only the content. Ignore style, length and citation markers like [1]."""


class JudgeError(RuntimeError):
    """The judge gave no usable verdict for one item."""


class Verdict(BaseModel):
    supported: Grade
    correct: Grade
    explanation: str = Field(description="One or two sentences on the grades.")


@dataclass
class AnswerItemResult:
    id: str
    answerable: bool
    refused: bool
    cites_expected_doc: bool
    supported: Grade | None
    correct: Grade | None
    explanation: str
    answer: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    error: str | None = None


class Judge:
    def __init__(self, client: Any, model: str) -> None:
        self.client = client
        self.model = model

    def grade(self, item: GoldenItem, answer: Answer) -> Verdict:
        sources = "\n\n".join(
            f"<source id='{r.chunk.chunk_id}'>\n{r.chunk.text}\n</source>" for r in answer.retrieved
        )
        try:
            response = self.client.messages.parse(
                model=self.model,
                # Thinking can't be turned off on current models and counts toward this limit.
                max_tokens=8000,
                messages=[
                    {
                        "role": "user",
                        "content": JUDGE_PROMPT.format(
                            question=item.question,
                            reference=item.reference or "(none given)",
                            sources=sources,
                            answer=answer.text,
                        ),
                    }
                ],
                output_format=Verdict,
            )
        except ValueError as e:  # the reply did not parse as a Verdict
            raise JudgeError(f"judge reply for {item.id} did not match the schema: {e}") from e
        stop = getattr(response, "stop_reason", None)
        if stop != "end_turn":
            # refusal, max_tokens or schema_enforcement_failed: there is no verdict to trust.
            raise JudgeError(f"judge stopped with {stop} for {item.id}")
        verdict = response.parsed_output
        if verdict is None:
            raise JudgeError(f"judge returned no verdict for {item.id}")
        return verdict  # type: ignore[no-any-return]


def _run_one(answerer: Answerer, judge: Judge, item: GoldenItem) -> AnswerItemResult:
    """Answer and grade one item; an error is recorded on the item instead of ending the run."""
    try:
        return _answer_and_grade(answerer, judge, item)
    except Exception as e:  # noqa: BLE001 - one failed item must not discard the paid-for rest
        return AnswerItemResult(
            id=item.id,
            answerable=item.answerable,
            refused=False,
            cites_expected_doc=False,
            supported=None,
            correct=None,
            explanation="",
            answer="",
            input_tokens=0,
            output_tokens=0,
            latency_s=0.0,
            error=f"{type(e).__name__}: {e}",
        )


def _answer_and_grade(answerer: Answerer, judge: Judge, item: GoldenItem) -> AnswerItemResult:
    answer = answerer.ask(item.question)
    expected_docs = {e.doc_id for e in item.expected}
    cited_docs = {c.chunk_id.split("#", 1)[0] for c in answer.citations}
    verdict = None if answer.refused else judge.grade(item, answer)
    return AnswerItemResult(
        id=item.id,
        answerable=item.answerable,
        refused=answer.refused,
        cites_expected_doc=bool(expected_docs & cited_docs),
        supported=verdict.supported if verdict else None,
        correct=verdict.correct if verdict else None,
        explanation=verdict.explanation if verdict else "",
        answer=answer.text,
        input_tokens=answer.usage.get("input_tokens", 0),
        output_tokens=answer.usage.get("output_tokens", 0),
        latency_s=answer.latency_s,
    )


@dataclass
class AnswerReport:
    items: list[AnswerItemResult]

    def errors(self) -> list[AnswerItemResult]:
        return [r for r in self.items if r.error]

    def metrics(self) -> dict[str, float]:
        # Items that failed are left out of the quality numbers and counted in error_rate,
        # which the gate holds at zero: a failure must not quietly raise an average.
        done = [r for r in self.items if not r.error]
        answerable = [r for r in done if r.answerable]
        unanswerable = [r for r in done if not r.answerable]
        answered = [r for r in done if not r.refused]

        def mean(xs: list[float]) -> float:
            return round(sum(xs) / len(xs), 4) if xs else 0.0

        latencies = sorted(r.latency_s for r in done) or [0.0]
        p95_index = max(0, round(0.95 * len(latencies)) - 1)
        return {
            "answer_rate": mean([0.0 if r.refused else 1.0 for r in answerable]),
            "correctness": mean([_POINTS[r.correct] if r.correct else 0.0 for r in answerable]),
            "groundedness": mean([_POINTS[r.supported] for r in answered if r.supported]),
            "cites_expected_doc": mean(
                [1.0 if r.cites_expected_doc else 0.0 for r in answerable if not r.refused]
            ),
            "refusal_accuracy": mean([1.0 if r.refused else 0.0 for r in unanswerable]),
            "latency_p50_s": round(statistics.median(latencies), 3),
            "latency_p95_s": round(latencies[p95_index], 3),
            "avg_input_tokens": mean([float(r.input_tokens) for r in done]),
            "avg_output_tokens": mean([float(r.output_tokens) for r in done]),
            "error_rate": mean([1.0 if r.error else 0.0 for r in self.items]),
        }


def evaluate_answers(
    answerer: Answerer, judge: Judge, items: list[GoldenItem], workers: int = 4
) -> AnswerReport:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda it: _run_one(answerer, judge, it), items))
    return AnswerReport(items=results)
