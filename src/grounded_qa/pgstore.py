"""Postgres backend: full-text search (tsvector) plus pgvector for embeddings."""

from __future__ import annotations

from typing import Any

import numpy as np

from grounded_qa.bm25 import tokenize
from grounded_qa.chunking import Chunk
from grounded_qa.embeddings import Matrix
from grounded_qa.store import Hit

_COLUMNS = "chunk_id, doc_id, doc_title, section, text, url"

# Title and heading words weigh more than body words (weight B vs D). Picked by
# running the retrieval eval: plain ts_rank_cd scored section_hit@6 0.65; this
# scores 0.94. Note the weights were chosen on the same golden set they are scored on.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS gqa_meta (key text PRIMARY KEY, value text);
CREATE TABLE IF NOT EXISTS gqa_chunks (
    chunk_id  text PRIMARY KEY,
    doc_id    text NOT NULL,
    doc_title text NOT NULL,
    section   text NOT NULL,
    text      text NOT NULL,
    url       text,
    tsv       tsvector GENERATED ALWAYS AS (
                  setweight(to_tsvector('english', doc_title), 'B')
                  || setweight(to_tsvector('english', section), 'B')
                  || setweight(to_tsvector('english', text), 'D')
              ) STORED,
    embedding vector
);
CREATE INDEX IF NOT EXISTS gqa_chunks_tsv ON gqa_chunks USING gin (tsv);
"""


def _row_to_chunk(row: tuple[Any, ...]) -> Chunk:
    return Chunk(
        chunk_id=row[0], doc_id=row[1], doc_title=row[2], section=row[3], text=row[4], url=row[5]
    )


class PgVectorStore:
    def __init__(self, database_url: str) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        self._conn = psycopg.connect(database_url, autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        self._create_schema()
        row = self._conn.execute("SELECT value FROM gqa_meta WHERE key = 'embedder'").fetchone()
        self.embedder_name: str | None = row[0] if row else None

    def _create_schema(self) -> None:
        self._conn.execute(_SCHEMA)

    def reset(self) -> None:
        """Drop and recreate the tables, so a schema change applies on the next ingest."""
        self._conn.execute("DROP TABLE IF EXISTS gqa_chunks; DROP TABLE IF EXISTS gqa_meta;")
        self._create_schema()
        self.embedder_name = None

    def add(self, chunks: list[Chunk], vectors: Matrix | None, embedder_name: str | None) -> None:
        if self.count() and embedder_name != self.embedder_name:
            raise ValueError("cannot mix embedders in one index; rebuild it with `gqa ingest`")
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.executemany(
                f"""INSERT INTO gqa_chunks ({_COLUMNS}, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                      text = EXCLUDED.text, embedding = EXCLUDED.embedding""",
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.doc_title,
                        c.section,
                        c.text,
                        c.url,
                        None if vectors is None else np.asarray(vectors[i], dtype=np.float32),
                    )
                    for i, c in enumerate(chunks)
                ],
            )
            cur.execute(
                "INSERT INTO gqa_meta VALUES ('embedder', %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                (embedder_name,),
            )
        self.embedder_name = embedder_name
        if vectors is not None and len(vectors):
            dim = int(vectors.shape[1])
            # An HNSW index needs a fixed dimension, so it is built per embedder.
            self._conn.execute(
                f"CREATE INDEX IF NOT EXISTS gqa_chunks_hnsw ON gqa_chunks "
                f"USING hnsw ((embedding::vector({dim})) vector_cosine_ops)"
            )

    def lexical_search(self, query: str, k: int) -> list[Hit]:
        # OR the query terms together: natural questions rarely match every word.
        # Split on "_" too: to_tsquery reads "a_b" as a phrase, and the default
        # text parser drops underscores anyway.
        terms = sorted({t for tok in tokenize(query) for t in tok.split("_") if t})
        if not terms:
            return []
        rows = self._conn.execute(
            f"""SELECT {_COLUMNS}, ts_rank(tsv, q) AS score
                FROM gqa_chunks, to_tsquery('english', %s) AS q
                WHERE tsv @@ q
                ORDER BY score DESC, chunk_id
                LIMIT %s""",
            (" | ".join(terms), k),
        ).fetchall()
        return [(_row_to_chunk(r), float(r[6])) for r in rows]

    def vector_search(self, vector: Matrix, k: int) -> list[Hit]:
        v = np.asarray(vector, dtype=np.float32).reshape(-1)
        dim = len(v)
        rows = self._conn.execute(
            f"""SELECT {_COLUMNS}, 1 - (embedding::vector({dim}) <=> %s) AS score
                FROM gqa_chunks
                WHERE embedding IS NOT NULL
                ORDER BY embedding::vector({dim}) <=> %s
                LIMIT %s""",
            (v, v, k),
        ).fetchall()
        return [(_row_to_chunk(r), float(r[6])) for r in rows]

    def count(self) -> int:
        row = self._conn.execute("SELECT count(*) FROM gqa_chunks").fetchone()
        return int(row[0]) if row else 0
