"""Unit tests for grounded answer generators using mocked HTTP transports."""

import json

import httpx
import pytest

from persian_rag.rag.generate import (
    GeminiGenerator,
    OllamaGenerator,
    OpenAIGenerator,
    list_ollama_models,
)


def test_gemini_generator_parses_answer_and_tokens() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {"answer": "تهران", "citations": ["d1", "bad"]}
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 12},
            },
        )

    gen = GeminiGenerator(api_key="test-key")
    gen._client = httpx.Client(transport=httpx.MockTransport(handler))
    res = gen.generate("پایتخت ایران کجاست؟", [("d1", "تهران پایتخت ایران است.")])
    assert res.answer == "تهران"
    assert res.citations == ["d1"]
    assert res.abstained is False
    assert res.input_tokens == 120
    assert res.output_tokens == 12


def test_ollama_generator_handles_abstention() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {"content": json.dumps({"answer": "نمی‌دانم", "citations": ["d1"]})},
                "prompt_eval_count": 80,
                "eval_count": 6,
            },
        )

    gen = OllamaGenerator(model="gemma3:12b")
    gen._client = httpx.Client(transport=httpx.MockTransport(handler))
    res = gen.generate("جمعیت مریخ چقدر است؟", [("d1", "تهران پایتخت ایران است.")])
    assert res.abstained is True
    assert res.citations == []


def test_gemini_generator_streams_sse_tokens() -> None:
    sse_body = (
        'data: {"candidates":[{"content":{"parts":[{"text":"تهران "}]}}]}\n\n'
        'data: {"candidates":[{"content":{"parts":[{"text":"است."}]}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body.encode("utf-8"))

    gen = GeminiGenerator(api_key="test-key")
    gen._client = httpx.Client(transport=httpx.MockTransport(handler))
    tokens = list(gen.generate_stream("پایتخت ایران؟", [("d1", "تهران پایتخت ایران است.")]))
    assert tokens == ["تهران ", "است."]


def test_openai_generator_parses_answer_headers_and_tokens() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization", "")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({"answer": "تهران", "citations": ["d1", "bad"]})
                        }
                    }
                ],
                "usage": {"prompt_tokens": 95, "completion_tokens": 8},
            },
        )

    gen = OpenAIGenerator(
        api_key="sk-test-123",
        model="llama-3.3-70b",
        base_url="https://api.groq.com/openai/v1/",
    )
    gen._client = httpx.Client(
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer sk-test-123"},
    )
    res = gen.generate("پایتخت ایران کجاست؟", [("d1", "تهران پایتخت ایران است.")])
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-test-123"
    assert res.model == "openai/llama-3.3-70b"
    assert res.answer == "تهران"
    assert res.citations == ["d1"]
    assert res.abstained is False
    assert res.input_tokens == 95
    assert res.output_tokens == 8


def test_openai_generator_handles_abstention_and_missing_key() -> None:
    with pytest.raises(ValueError, match="API key is required"):
        OpenAIGenerator(api_key="")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({"answer": "نمی‌دانم", "citations": ["d1"]})
                        }
                    }
                ]
            },
        )

    gen = OpenAIGenerator(api_key="sk-test-123")
    gen._client = httpx.Client(transport=httpx.MockTransport(handler))
    res = gen.generate("جمعیت مریخ؟", [("d1", "تهران پایتخت ایران است.")])
    assert res.abstained is True
    assert res.citations == []


def test_openai_generator_streams_sse_tokens() -> None:
    sse_body = (
        'data: {"choices":[{"delta":{"content":"تهران "}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"پایتخت"}}]}\n\n'
        'data: {"choices":[{"delta":{}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body.encode())

    gen = OpenAIGenerator(api_key="sk-test-123")
    gen._client = httpx.Client(transport=httpx.MockTransport(handler))
    tokens = list(gen.generate_stream("پایتخت؟", [("d1", "تهران پایتخت ایران است.")]))
    assert tokens == ["تهران ", "پایتخت"]


def test_list_ollama_models_parses_and_sorts_tags() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "qwen2.5:7b",
                        "size": 4680000000,
                        "details": {"parameter_size": "7.6B", "family": "qwen2"},
                    },
                    {
                        "name": "bge-m3:latest",
                        "size": 1150000000,
                        "details": {"parameter_size": "567M", "family": "bert"},
                    },
                    {"name": ""},
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        models = list_ollama_models("http://localhost:11434/", client=client)

    assert [m.name for m in models] == ["bge-m3:latest", "qwen2.5:7b"]
    assert models[0].parameter_size == "567M"
    assert models[0].family == "bert"
    assert models[1].size_bytes == 4680000000
