from types import SimpleNamespace

import anthropic
import httpx
from conftest import FakeClient
from fastapi.testclient import TestClient

from grounded_qa.api import create_app
from grounded_qa.config import Settings
from grounded_qa.retrieval import HybridRetriever


def _client(settings: Settings, retriever: HybridRetriever, fake: object) -> TestClient:
    return TestClient(create_app(settings, retriever, fake))


def test_health_and_search(
    settings: Settings, retriever: HybridRetriever, cited_response: SimpleNamespace
) -> None:
    with _client(settings, retriever, FakeClient(cited_response)) as c:
        assert c.get("/healthz").json()["status"] == "ok"
        hits = c.post("/search", json={"query": "dict union", "k": 2}).json()
        assert len(hits) == 2
        assert hits[0]["chunk_id"].startswith("pep-9002#")


def test_ask_returns_answer_citations_and_sources(
    settings: Settings, retriever: HybridRetriever, cited_response: SimpleNamespace
) -> None:
    with _client(settings, retriever, FakeClient(cited_response)) as c:
        body = c.post("/ask", json={"question": "Can the walrus be a bare statement?"}).json()
    assert body["refused"] is False
    assert body["citations"][0]["number"] == 1
    assert body["sources"]
    assert body["usage"]["input_tokens"] == 120


def test_ask_validates_input(
    settings: Settings, retriever: HybridRetriever, cited_response: SimpleNamespace
) -> None:
    with _client(settings, retriever, FakeClient(cited_response)) as c:
        assert c.post("/ask", json={"question": "hi"}).status_code == 422


def test_rate_limit_maps_to_429(settings: Settings, retriever: HybridRetriever) -> None:
    class Limited:
        def create(self, **_: object) -> None:
            request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
            raise anthropic.RateLimitError(
                "slow down", response=httpx.Response(429, request=request), body=None
            )

    fake = SimpleNamespace(messages=Limited(), beta=SimpleNamespace(messages=Limited()))
    with _client(settings, retriever, fake) as c:
        assert c.post("/ask", json={"question": "dict union?"}).status_code == 429


def test_demo_page_is_served(
    settings: Settings, retriever: HybridRetriever, cited_response: SimpleNamespace
) -> None:
    with _client(settings, retriever, FakeClient(cited_response)) as c:
        page = c.get("/")
    assert page.status_code == 200
    assert "<form" in page.text
