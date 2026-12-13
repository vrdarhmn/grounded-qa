from types import SimpleNamespace

from conftest import FakeClient, fake_response, text_block

from grounded_qa.answer import (
    REFUSAL_TEXT,
    Answerer,
    build_user_content,
    is_refusal,
    parse_response,
)
from grounded_qa.config import Settings
from grounded_qa.retrieval import HybridRetriever


def test_user_content_is_search_results_then_question(retriever: HybridRetriever) -> None:
    retrieved = retriever.retrieve("dict union right operand")
    content = build_user_content("Which value wins?", retrieved)
    assert [b["type"] for b in content[:-1]] == ["search_result"] * len(retrieved)
    assert content[-1] == {"type": "text", "text": "Which value wins?"}
    first = content[0]
    assert first["citations"] == {"enabled": True}
    assert first["source"] == retrieved[0].chunk.source
    assert all(block["type"] == "text" for block in first["content"])


def test_parse_numbers_citations_by_source(
    retriever: HybridRetriever, cited_response: SimpleNamespace
) -> None:
    retrieved = retriever.retrieve("walrus top level statement")
    text, citations, refused = parse_response("q", cited_response, retrieved)
    assert not refused
    assert text.endswith("parenthesized there.[1]")
    assert len(citations) == 1
    assert citations[0].number == 1
    assert citations[0].chunk_id == retrieved[0].chunk.chunk_id


def test_duplicate_citations_are_merged(retriever: HybridRetriever) -> None:
    cit = {
        "search_result_index": 1,
        "cited_text": "same",
        "title": "t",
        "source": "s",
        "start_block_index": 0,
        "end_block_index": 0,
    }
    response = fake_response([text_block("A.", [cit]), text_block(" B.", [cit])])
    retrieved = retriever.retrieve("walrus")
    text, citations, _ = parse_response("q", response, retrieved)
    assert text == "A.[1] B.[1]"
    assert len(citations) == 1


def test_out_of_range_citation_is_ignored(retriever: HybridRetriever) -> None:
    cit = {
        "search_result_index": 99,
        "cited_text": "x",
        "title": "t",
        "source": "s",
        "start_block_index": 0,
        "end_block_index": 0,
    }
    _, citations, _ = parse_response("q", fake_response([text_block("A.", [cit])]), [])
    assert citations == []


def test_refusal_sentence_without_citations_counts_as_refused() -> None:
    response = fake_response([text_block(REFUSAL_TEXT)])
    text, citations, refused = parse_response("q", response, [])
    assert refused and text == REFUSAL_TEXT and citations == []
    assert is_refusal("  i can't answer that from the provided   sources.")


def test_policy_refusal_stop_reason() -> None:
    response = fake_response([], stop_reason="refusal")
    assert parse_response("q", response, []) == (REFUSAL_TEXT, [], True)


def test_answerer_uses_fallback_beta_and_records_usage(
    retriever: HybridRetriever, settings: Settings, cited_response: SimpleNamespace
) -> None:
    client = FakeClient(cited_response)
    answer = Answerer(retriever, client, settings).ask("Can the walrus be a bare statement?")
    (call,) = client.beta.messages.calls
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["fallbacks"] == "default"
    assert call["model"] == settings.model
    assert call["output_config"] == {"effort": settings.effort}
    assert "thinking" not in call
    assert client.messages.calls == []
    assert answer.usage == {"input_tokens": 120, "output_tokens": 30}
    assert answer.citations and not answer.refused


def test_answerer_without_fallback_uses_plain_create(
    retriever: HybridRetriever, settings: Settings, cited_response: SimpleNamespace
) -> None:
    client = FakeClient(cited_response)
    settings.refusal_fallback = False
    Answerer(retriever, client, settings).ask("walrus")
    assert len(client.messages.calls) == 1
    assert client.beta.messages.calls == []
