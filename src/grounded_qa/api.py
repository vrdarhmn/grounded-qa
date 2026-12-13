"""HTTP API and a one-page demo UI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.resources import files
from typing import Any

import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from grounded_qa.answer import Answerer
from grounded_qa.config import Settings, get_settings
from grounded_qa.retrieval import HybridRetriever
from grounded_qa.service import build_retriever


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=6, ge=1, le=50)


class Source(BaseModel):
    chunk_id: str
    title: str
    section: str
    url: str | None
    score: float
    ranks: dict[str, int]


class CitationOut(BaseModel):
    number: int
    chunk_id: str
    source: str
    cited_text: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[CitationOut]
    sources: list[Source]
    model: str | None
    usage: dict[str, int]
    latency_s: float


def create_app(
    settings: Settings | None = None,
    retriever: HybridRetriever | None = None,
    client: Any | None = None,
) -> FastAPI:
    state: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        s = settings or get_settings()
        r = retriever or build_retriever(s)
        state["retriever"] = r
        state["answerer"] = Answerer(r, client or anthropic.Anthropic(), s)
        yield

    app = FastAPI(title="Grounded Q&A", version="0.1.0", lifespan=lifespan)

    def sources_of(results: list[Any]) -> list[Source]:
        return [
            Source(
                chunk_id=r.chunk.chunk_id,
                title=r.chunk.doc_title,
                section=r.chunk.section,
                url=r.chunk.url,
                score=round(r.score, 5),
                ranks=r.ranks,
            )
            for r in results
        ]

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "chunks": state["retriever"].store.count()}

    @app.post("/search", response_model=list[Source])
    def search(req: SearchRequest) -> list[Source]:
        return sources_of(state["retriever"].retrieve(req.query, top_k=req.k))

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        try:
            answer = state["answerer"].ask(req.question)
        except anthropic.RateLimitError as e:
            raise HTTPException(429, "The model is rate limited; try again shortly.") from e
        except anthropic.APIConnectionError as e:
            raise HTTPException(502, "Could not reach the model API.") from e
        except anthropic.APIStatusError as e:
            raise HTTPException(502, f"Model API error ({e.status_code}).") from e
        return AskResponse(
            answer=answer.text,
            refused=answer.refused,
            citations=[
                CitationOut(
                    number=c.number, chunk_id=c.chunk_id, source=c.source, cited_text=c.cited_text
                )
                for c in answer.citations
            ],
            sources=sources_of(answer.retrieved),
            model=answer.model,
            usage=answer.usage,
            latency_s=answer.latency_s,
        )

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (files("grounded_qa") / "static" / "index.html").read_text(encoding="utf-8")

    return app


app = create_app()
