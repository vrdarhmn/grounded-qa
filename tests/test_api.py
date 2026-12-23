import threading
from types import SimpleNamespace

import anthropic
import httpx
from conftest import FakeClient
from fastapi.testclient import TestClient
from pydantic import SecretStr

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


def test_api_key_guards_ask_and_search_but_not_health(
    settings: Settings, retriever: HybridRetriever, cited_response: SimpleNamespace
) -> None:
    keyed = settings.model_copy(update={"api_key": SecretStr("s3cret-key")})
    with _client(keyed, retriever, FakeClient(cited_response)) as c:
        assert c.get("/healthz").status_code == 200
        assert c.get("/").status_code == 200
        question = {"question": "Can the walrus be a bare statement?"}
        assert c.post("/ask", json=question).status_code == 401
        wrong = {"Authorization": "Bearer nope"}
        assert c.post("/ask", json=question, headers=wrong).status_code == 401
        assert c.post("/search", json={"query": "dict union"}).status_code == 401
        right = {"Authorization": "Bearer s3cret-key"}
        assert c.post("/ask", json=question, headers=right).status_code == 200
        assert c.post("/search", json={"query": "dict union"}, headers=right).status_code == 200


def test_too_many_concurrent_asks_get_503(
    settings: Settings, retriever: HybridRetriever, cited_response: SimpleNamespace
) -> None:
    entered, release = threading.Event(), threading.Event()

    class Slow:
        def create(self, **_: object) -> SimpleNamespace:
            entered.set()
            release.wait(timeout=10)
            return cited_response

    fake = SimpleNamespace(messages=Slow(), beta=SimpleNamespace(messages=Slow()))
    one = settings.model_copy(update={"max_concurrent_asks": 1})
    question = {"question": "Can the walrus be a bare statement?"}
    with _client(one, retriever, fake) as c:
        statuses: list[int] = []
        first = threading.Thread(
            target=lambda: statuses.append(c.post("/ask", json=question).status_code)
        )
        first.start()
        assert entered.wait(timeout=10)
        busy = c.post("/ask", json=question)
        release.set()
        first.join(timeout=10)
        assert busy.status_code == 503 and busy.headers["retry-after"] == "2"
        assert statuses == [200]
        assert c.post("/ask", json=question).status_code == 200


def test_ask_reports_a_truncated_answer(
    settings: Settings, retriever: HybridRetriever, cited_response: SimpleNamespace
) -> None:
    cited_response.stop_reason = "max_tokens"
    with _client(settings, retriever, FakeClient(cited_response)) as c:
        body = c.post("/ask", json={"question": "Can the walrus be a bare statement?"}).json()
    assert body["truncated"] is True
