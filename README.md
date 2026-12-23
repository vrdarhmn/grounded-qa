# Grounded Q&A with an eval gate

A question-answering service that answers only from your documents, cites the
exact sentences it used, and says "I can't answer that" when the documents
don't cover the question. A golden question set runs in CI, and the build
fails if retrieval or answer quality drops below set thresholds.

The sample corpus is 20 Python Enhancement Proposals (PEPs), so you can try it
on questions like "Why are there no binary f-strings?".

![CI](https://github.com/vrdarhmn/grounded-qa/actions/workflows/ci.yml/badge.svg)

## What it does

- **Hybrid retrieval:** BM25 (or Postgres full-text search) plus optional dense
  embeddings, merged with Reciprocal Rank Fusion, with optional reranking.
- **Cited answers:** retrieved chunks go to Claude as `search_result` blocks with
  citations turned on, so every claim comes back tied to a source and a quote.
- **Refuses instead of guessing:** when the sources don't hold the answer, it
  returns one fixed sentence, which the eval can check for.
- **Eval gate:** 48 answerable and 10 unanswerable golden questions. Retrieval
  metrics are free and deterministic; answer metrics use an LLM judge.
- **Two storage backends:** an in-memory index saved to files, or Postgres with
  `tsvector` and `pgvector`. Both pass the same gate.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        D[Documents<br/>md / rst / txt] --> C[Chunk by section<br/>with overlap]
        C --> E[Embed<br/>optional]
        C --> S[(Index<br/>files or Postgres)]
        E --> S
    end
    subgraph Ask
        Q[Question] --> L[Lexical search<br/>BM25 / tsvector]
        Q --> V[Vector search<br/>pgvector / NumPy]
        L --> F[Reciprocal Rank Fusion]
        V --> F
        F --> R[Rerank<br/>optional]
        R --> M[Claude with search_result<br/>blocks and citations]
        M --> A[Answer + citations<br/>or refusal]
    end
    S --> L
    S --> V
    subgraph CI
        G[Golden set] --> RE[Retrieval eval<br/>hit@k, MRR]
        G --> AE[Answer eval<br/>LLM judge]
        RE --> T{Thresholds}
        AE --> T
        T -->|below| X[Build fails]
    end
```

## Quick start

```bash
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=...        # only needed for `ask`, `serve` /ask and the answer eval

gqa ingest                           # build the index from data/peps
gqa search "why no binary f-strings" # retrieval only, no API call
gqa ask "Why are there no binary f-strings?"
gqa serve                            # API and demo page at http://127.0.0.1:8000
```

With Docker (Postgres + pgvector and the API):

```bash
ANTHROPIC_API_KEY=... docker compose up --build
```

### API

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| GET | `/healthz` | | status and chunk count |
| POST | `/search` | `{"query": "...", "k": 6}` | ranked chunks with scores and per-retriever ranks |
| POST | `/ask` | `{"question": "..."}` | answer, `refused`, `truncated`, citations with quotes, sources, token usage, latency |
| GET | `/` | | demo page |

Every `/ask` call is paid for with your API key. Set `GQA_API_KEY` on any server other people can
reach: `/ask` and `/search` then need `Authorization: Bearer <key>` (the demo page asks for it
once per tab), while `/healthz` and `/` stay open for health checks. `GQA_MAX_CONCURRENT_ASKS`
caps the model calls in flight; past it, `/ask` answers 503 with `Retry-After`.

## Evals

```bash
gqa eval --suite retrieval --gate    # free, runs in seconds
gqa eval --suite answer --gate       # calls the model and the judge
```

Golden questions live in `evals/golden.jsonl`; each names the PEP and section
that holds the answer and a short reference answer. Thresholds live in
`evals/thresholds.toml`. A test checks that every section named in the golden
set exists in the corpus, so a typo can't pass as a retrieval miss.

| Suite | Metric | What it measures |
| --- | --- | --- |
| retrieval | `section_hit@6` | the right section is in the top 6 |
| retrieval | `doc_hit@6` | the right document is in the top 6 |
| retrieval | `section_mrr` | how high the right section ranks |
| answer | `correctness` | judge: answer matches the reference (yes / partly / no) |
| answer | `groundedness` | judge: every claim is supported by the retrieved text |
| answer | `cites_expected_doc` | a citation points at the document that holds the answer |
| answer | `refusal_accuracy` | unanswerable questions get the refusal sentence |
| answer | `answer_rate` | answerable questions are not refused |
| answer | `latency_p95_s` | 95th percentile time per question |

### Current results

Retrieval, lexical only (no embedding key needed), 48 answerable questions:

| Backend | section_hit@6 | doc_hit@6 | section_mrr |
| --- | --- | --- | --- |
| In-memory BM25 | 0.94 | 1.00 | 0.78 |
| Postgres `tsvector` (weighted) | 0.94 | 0.96 | 0.84 |

The gate earned its place early: Postgres's default `ts_rank_cd` ranking scored
0.65 / 0.94 / 0.35 on the same questions and failed the build. Weighting title
and heading words above body words fixed it. Those weights were tuned on this
same golden set, so a held-out set would give a fairer number.

The answer suite needs an `ANTHROPIC_API_KEY`. Its results appear in the CI job
summary and as a downloadable artifact once the key is added as a repository
secret.

## Configuration

Everything is set with environment variables prefixed `GQA_` (see
`src/grounded_qa/config.py` and `.env.example`).

| Variable | Default | Notes |
| --- | --- | --- |
| `GQA_STORE` | `memory` | `memory` or `postgres` |
| `GQA_DATABASE_URL` | local Postgres | used when `GQA_STORE=postgres` |
| `GQA_EMBEDDER` | `none` | `none`, `voyage` (needs `VOYAGE_API_KEY`), `fastembed` (local model), `hashing` (tests only) |
| `GQA_RERANKER` | `none` | `none` or `voyage` |
| `GQA_MODEL` | `claude-sonnet-5-5` | the answering model |
| `GQA_JUDGE_MODEL` | `claude-sonnet-5-5` | the eval judge |
| `GQA_EFFORT` | `medium` | `low`, `medium` or `high` |
| `GQA_CORPUS_DIR` | `data/peps` | point it at your own documents |
| `GQA_API_KEY` | unset | when set, `/ask` and `/search` need `Authorization: Bearer <key>` |
| `GQA_MAX_CONCURRENT_ASKS` | `4` | model calls in flight before `/ask` answers 503 |

## Deploying

The image serves the API on port 8000 and reads all settings from the
environment, so it runs on any container platform.

- **Azure:** Azure Container Apps for the API, Azure Database for PostgreSQL
  (flexible server) with the `vector` extension enabled, and the API key in a
  Container Apps secret.
- **AWS:** App Runner or ECS on Fargate for the API, Amazon RDS for PostgreSQL
  with `pgvector`, and the API key in Secrets Manager.

Run `gqa ingest` once against the database (as a job or a one-off task) before
traffic arrives. Set `GQA_API_KEY` from the platform's secret store as well: the
image listens on all interfaces and every question costs money.

## Project layout

```
src/grounded_qa/
  corpus.py, chunking.py      load documents, split by section
  bm25.py, embeddings.py      lexical scoring, embedding backends
  store.py, pgstore.py        in-memory and Postgres indexes
  retrieval.py                hybrid search, RRF, reranking
  answer.py                   prompt, citations, refusals
  api.py, cli.py              FastAPI service and `gqa` command
  evals/                      golden set loader, retrieval and answer evals, gate
evals/                        golden.jsonl, thresholds.toml
tests/                        offline tests with a fake model client
docs/design-notes.md          why things are built this way
```

## License

MIT for the code. The sample PEPs are public domain or CC0; see `data/README.md`.
