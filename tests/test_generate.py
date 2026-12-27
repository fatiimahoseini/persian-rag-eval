"""Unit tests for grounded answer generators using mocked HTTP transports."""

import json

import httpx

from persian_rag.rag.generate import GeminiGenerator, OllamaGenerator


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
