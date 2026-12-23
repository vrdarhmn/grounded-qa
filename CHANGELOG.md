# Changelog

## 0.2.0 (2026-12-24)

API

- `GQA_API_KEY`: when set, `/ask` and `/search` need `Authorization: Bearer <key>`. Before, anyone
  who could reach the server could spend the Anthropic key, and the Docker image listens on all
  interfaces. The server logs a warning when it starts without one.
- `GQA_MAX_CONCURRENT_ASKS` (default 4) caps model calls in flight; past it `/ask` answers 503
  with `Retry-After` instead of queueing without limit.
- `/ask` returns `truncated` when the answer stopped at the token limit, and the demo page says so.

Evals

- The judge checks why the model stopped. A reply cut off at the token limit, a refusal or
  `schema_enforcement_failed` used to be read as a verdict or end the run; now it is an error.
- The judge's token limit went from 2,000 to 8,000: thinking can't be turned off on current
  models and counts toward it.
- One failed item no longer ends the run and throws away the answers already paid for. Failed
  items are listed, left out of the quality numbers and counted in `error_rate`, which the gate
  holds at zero.

Fixes and project

- `gqa eval` crashed on Windows consoles printing `≥`; the CLI now writes UTF-8.
- CI tests Python 3.11 to 3.14 with every action pinned to a commit and cancels superseded runs.
  Dependabot covers actions, pip and the Dockerfile.
