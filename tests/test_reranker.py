"""Unit tests for reranker interface using mocked HTTP transport."""

import json

import httpx

from persian_rag.rag.reranker import CrossEncoderReranker, GeminiListwiseReranker


def test_gemini_listwise_reranker_parses_json_indices() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps([1, 0])}]}}]},
        )

    reranker = GeminiListwiseReranker(api_key="test-key")
    reranker._client = httpx.Client(transport=httpx.MockTransport(handler))
    hits = reranker.rerank("تهران", [("d1", "متن اول"), ("d2", "متن دوم")], top_k=2)
    assert [doc_id for doc_id, _ in hits] == ["d2", "d1"]


def test_cross_encoder_reranker_raises_helpful_error_when_torch_missing() -> None:
    import pytest

    with pytest.raises(ImportError, match="uv sync --extra rerank"):
        CrossEncoderReranker(model_name="BAAI/bge-reranker-v2-m3")
