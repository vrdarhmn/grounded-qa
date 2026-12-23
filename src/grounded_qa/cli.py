"""Command line: gqa ingest | search | ask | eval | serve."""

from __future__ import annotations

import io
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import typer

from grounded_qa.config import get_settings
from grounded_qa.evals.dataset import load_golden
from grounded_qa.evals.gate import load_thresholds, markdown_report, run_gate
from grounded_qa.evals.retrieval_eval import evaluate_retrieval
from grounded_qa.service import build_answerer, build_retriever, ingest

app = typer.Typer(add_completion=False, help="Grounded Q&A over your documents.")


@app.callback()
def _utf8_console() -> None:
    """Print UTF-8 even where the console code page can't show the report (Windows)."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")


GOLDEN = Path("evals/golden.jsonl")
THRESHOLDS = Path("evals/thresholds.toml")


@app.command("ingest")
def ingest_cmd() -> None:
    """Load, chunk, embed and index the corpus (replaces the existing index)."""
    stats = ingest(get_settings())
    typer.echo(json.dumps(stats))


@app.command()
def search(query: str, k: int = typer.Option(6, help="Results to show.")) -> None:
    """Show what retrieval finds, without calling the model."""
    for n, r in enumerate(build_retriever(get_settings()).retrieve(query, top_k=k), start=1):
        c = r.chunk
        snippet = " ".join(c.text.split())[:160]
        typer.echo(f"{n}. {c.doc_title} > {c.section}  (score {r.score:.4f})")
        typer.echo(f"   {c.chunk_id}  {r.ranks}")
        typer.echo(f"   {snippet}...")


@app.command()
def ask(question: str) -> None:
    """Answer a question with citations."""
    answer = build_answerer(get_settings()).ask(question)
    typer.echo(answer.text)
    for c in answer.citations:
        typer.echo(f"  [{c.number}] {c.source}")


def _write_summary(markdown: str, report_path: Path | None) -> None:
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("a", encoding="utf-8") as f:
            f.write(markdown + "\n")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(markdown + "\n")


@app.command("eval")
def eval_cmd(
    suite: str = typer.Option("retrieval", help="retrieval (free) or answer (calls the model)."),
    golden: Path = typer.Option(GOLDEN),
    thresholds: Path = typer.Option(THRESHOLDS),
    gate: bool = typer.Option(False, help="Exit with an error if any threshold fails."),
    out: Path | None = typer.Option(None, help="Write per-question results as JSON here."),
    report: Path | None = typer.Option(None, help="Append a Markdown summary here."),
    limit: int | None = typer.Option(None, help="Only run the first N questions."),
) -> None:
    """Run an eval suite and optionally gate on thresholds."""
    settings = get_settings()
    items = load_golden(golden)[:limit]
    if suite == "retrieval":
        rreport = evaluate_retrieval(build_retriever(settings), items, settings.top_k)
        metrics = rreport.metrics()
        details: list[dict[str, object]] = [asdict(r) for r in rreport.items]
        for miss in rreport.misses():
            typer.echo(f"miss {miss.id}: {miss.question}")
    elif suite == "answer":
        import anthropic

        from grounded_qa.evals.answer_eval import Judge, evaluate_answers

        client = anthropic.Anthropic()
        areport = evaluate_answers(
            build_answerer(settings, client), Judge(client, settings.judge_model), items
        )
        metrics = areport.metrics()
        details = [asdict(r) for r in areport.items]
        for failed_item in areport.errors():
            typer.echo(f"error {failed_item.id}: {failed_item.error}", err=True)
    else:
        raise typer.BadParameter("suite must be 'retrieval' or 'answer'")

    checks = run_gate(suite, metrics, load_thresholds(thresholds))
    if suite == "retrieval":
        counted = [i for i in items if i.answerable]
        setup = f"store: {settings.store}, embeddings: {settings.embedder}"
    else:
        counted = items
        setup = f"model: {settings.model}"
    md = markdown_report(f"{suite} eval ({len(counted)} questions; {setup})", metrics, checks)
    typer.echo(md)
    _write_summary(md, report)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"metrics": metrics, "items": details}, indent=2), encoding="utf-8"
        )
    failed = [c for c in checks if not c.passed]
    if gate and failed:
        names = ", ".join(f"{c.metric}={c.value}" for c in failed)
        typer.echo(f"Eval gate failed: {names}", err=True)
        raise typer.Exit(code=1)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the HTTP API and demo page."""
    import uvicorn

    uvicorn.run("grounded_qa.api:app", host=host, port=port)


if __name__ == "__main__":
    app()
