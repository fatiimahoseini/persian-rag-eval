"""Grounded Persian answer generation behind a swappable LLM interface."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

import httpx

from persian_rag.eval.qa_metrics import is_abstention
from persian_rag.rag.embedders import _is_local_url
from persian_rag.rag.http_utils import post_json_with_retry

_SYSTEM_PROMPT = (
    "تو یک دستیار دقیق پرسش‌وپاسخ فارسی هستی. فقط و فقط بر اساس متن‌های داده‌شده پاسخ بده.\n"
    "قواعد:\n"
    "1. پاسخ را بسیار کوتاه، دقیق و مستقیم به فارسی بنویس.\n"
    "2. اگر پاسخ سؤال در متن‌های داده‌شده نیست یا کافی نیست، دقیقاً بنویس: «نمی‌دانم».\n"
    "3. خروجی را فقط به شکل JSON معتبر با این ساختار بده:\n"
    '{"answer": "متن پاسخ یا نمی‌دانم", "citations": ["doc_id"]}'
)


@dataclass(frozen=True)
class GenerationResult:
    """Structured answer returned by any Generator provider."""

    answer: str
    citations: list[str]
    abstained: bool
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class Generator(Protocol):
    """Common interface for grounded QA answer generators."""

    name: str

    def generate(self, question: str, contexts: list[tuple[str, str]]) -> GenerationResult: ...


def _build_user_prompt(question: str, contexts: list[tuple[str, str]]) -> str:
    passages = "\n\n".join(f"[{doc_id}]\n{text}" for doc_id, text in contexts)
    return f"متن‌های بازیابی‌شده:\n{passages}\n\nسؤال: {question}"


def _parse_json_response(
    raw_text: str, valid_ids: set[str]
) -> tuple[str, list[str]]:
    """Parse structured JSON answer; fall back gracefully if a local LLM wraps markdown."""
    cleaned = raw_text.strip()
    fenced = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if fenced:
        try:
            data = json.loads(fenced.group(0))
            answer = str(data.get("answer", "")).strip() or "نمی‌دانم"
            raw_cites = data.get("citations") or []
            citations = [str(c) for c in raw_cites if str(c) in valid_ids]
            return answer, citations
        except json.JSONDecodeError:
            pass
    return cleaned or "نمی‌دانم", []


class GeminiGenerator:
    """Grounded QA generator backed by Google Gemini generateContent REST API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout: float = 45.0,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiGenerator")
        self.model = model
        self.name = f"gemini/{model}"
        self._endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        )
        self._client = httpx.Client(
            timeout=timeout,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        )

    def generate(self, question: str, contexts: list[tuple[str, str]]) -> GenerationResult:
        if not contexts:
            return GenerationResult(
                answer="نمی‌دانم", citations=[], abstained=True, model=self.name
            )
        payload = {
            "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
            "contents": [{"parts": [{"text": _build_user_prompt(question, contexts)}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        }
        body = post_json_with_retry(self._client, self._endpoint, payload)
        raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
        usage = body.get("usageMetadata") or {}
        valid_ids = {doc_id for doc_id, _ in contexts}
        answer, citations = _parse_json_response(raw_text, valid_ids)
        abstained = is_abstention(answer)
        if abstained:
            citations = []
        return GenerationResult(
            answer=answer,
            citations=citations,
            abstained=abstained,
            model=self.name,
            input_tokens=usage.get("promptTokenCount"),
            output_tokens=usage.get("candidatesTokenCount"),
        )


class OllamaGenerator:
    """Grounded QA generator backed by a local Ollama /api/chat endpoint."""

    def __init__(
        self,
        model: str = "gemma3:12b",
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.name = f"ollama/{model}"
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout, trust_env=not _is_local_url(self.base_url))

    def generate(self, question: str, contexts: list[tuple[str, str]]) -> GenerationResult:
        if not contexts:
            return GenerationResult(
                answer="نمی‌دانم", citations=[], abstained=True, model=self.name
            )
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(question, contexts)},
            ],
        }
        resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        body = resp.json()
        raw_text = body["message"]["content"]
        valid_ids = {doc_id for doc_id, _ in contexts}
        answer, citations = _parse_json_response(raw_text, valid_ids)
        abstained = is_abstention(answer)
        if abstained:
            citations = []
        return GenerationResult(
            answer=answer,
            citations=citations,
            abstained=abstained,
            model=self.name,
            input_tokens=body.get("prompt_eval_count"),
            output_tokens=body.get("eval_count"),
        )
