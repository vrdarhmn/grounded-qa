# Design notes

Short answers to "why did you build it this way?"

## Citations come from the API, not from the prompt

Retrieved chunks are sent as `search_result` content blocks with
`citations: {enabled: true}`. The response then carries structured citations
(source, title, quoted text) for each claim, so the service doesn't have to ask
the model to format references and then parse them. Each chunk is split into
one text block per paragraph, because a citation points at whole blocks.

Citations can't be combined with structured outputs, so the answer is plain
text with citations, and only the judge uses structured output.

## Refusal is one fixed sentence

The system prompt asks for one exact sentence when the sources don't answer
the question. That makes refusals countable: `refusal_accuracy` on unanswerable
questions and `answer_rate` on answerable ones pull in opposite directions, so
the gate catches a model that refuses too much as well as one that guesses.

A separate case is a safety refusal from the API (`stop_reason: "refusal"`).
Requests opt into the server-side fallback, which retries on a fallback model;
if a refusal still comes back, it is treated as a refused answer.

## Hybrid retrieval with Reciprocal Rank Fusion

Lexical search is strong on exact terms such as `removeprefix` or `NoReturn`;
dense search helps when the question uses different words from the document.
RRF merges the two ranked lists using ranks only, so their scores never need to
be on the same scale. Each result keeps its rank from each retriever, which the
`/search` endpoint returns for debugging.

## Two backends, one gate

The in-memory store needs nothing installed and is what CI's fast path and the
Docker image use. The Postgres store is what a real deployment would use. Both
run the same retrieval eval in CI. That is how the weaker default Postgres
ranking was found (section_hit@6 0.65 against 0.94 for BM25) and fixed with
`setweight` on title and heading words.

## What the evals don't prove yet

- The golden set was written by reading the PEPs, and the Postgres weights were
  tuned on it. A held-out set written separately would be a fairer test.
- The judge is a model too. Spot-check its verdicts in `eval-results/answer.json`
  when the numbers move.
- The sample corpus is English technical text. Other languages need their own
  golden questions and a matching full-text configuration in Postgres.
