"""Swappable reranker interface: Cross-Encoder (with optional LoRA) and Gemini listwise."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol

import httpx

from persian_rag.rag.http_utils import post_json_with_retry
from persian_rag.rag.normalize import normalize_text


class Reranker(Protocol):
    """Common interface for passage rerankers."""

    name: str

    def rerank(
        self, query: str, docs: list[tuple[str, str]], top_k: int = 5
    ) -> list[tuple[str, float]]: ...


class CrossEncoderReranker:
    """Local HuggingFace Cross-Encoder reranker with optional merged LoRA adapter.

    Requires optional dependencies: `transformers` and `torch` (plus `peft` if
    loading an adapter).
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        adapter_path: str | None = None,
        max_length: int = 512,
        device: str | None = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "CrossEncoderReranker requires `torch` and `transformers`. "
                "Install with: uv sync --extra rerank"
            ) from exc

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)

        if adapter_path:
            from peft import PeftModel

            if not Path(adapter_path).exists():
                raise FileNotFoundError(f"LoRA adapter path not found: {adapter_path}")
            peft_model = PeftModel.from_pretrained(model, adapter_path)
            # Merge LoRA weights into base model to eliminate adapter inference overhead.
            model = peft_model.merge_and_unload()
            self.name = f"cross-encoder/{model_name}+lora"
        else:
            self.name = f"cross-encoder/{model_name}"

        self.model = model.to(self.device)
        self.model.eval()

    def rerank(
        self, query: str, docs: list[tuple[str, str]], top_k: int = 5
    ) -> list[tuple[str, float]]:
        if not docs:
            return []
        norm_q = normalize_text(query)
        pairs = [(norm_q, normalize_text(text)) for _, text in docs]
        with self._torch.inference_mode():
            inputs = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**inputs).logits.view(-1).float().cpu().tolist()

        scored = sorted(
            zip([doc_id for doc_id, _ in docs], logits, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )
        return [(doc_id, float(score)) for doc_id, score in scored[:top_k]]


class GeminiListwiseReranker:
    """Zero-download listwise reranker using Gemini generateContent JSON output."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiListwiseReranker")
        self.model = model
        self.name = f"gemini-rerank/{model}"
        self._endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        )
        self._client = httpx.Client(
            timeout=timeout,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        )

    def rerank(
        self, query: str, docs: list[tuple[str, str]], top_k: int = 5
    ) -> list[tuple[str, float]]:
        if not docs:
            return []
        candidates = "\n".join(f"[{i}] {text[:500]}" for i, (_, text) in enumerate(docs))
        prompt = (
            "You are a Persian retrieval reranker. Given a question and numbered passages, "
            "return ONLY a JSON array of passage indices ordered from most relevant to least "
            f"relevant (top {min(top_k, len(docs))}).\n\n"
            f"Question: {query}\n\nPassages:\n{candidates}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        }
        data = post_json_with_retry(self._client, self._endpoint, payload)
        raw = data["candidates"][0]["content"]["parts"][0]["text"]
        indices = self._parse_indices(raw, len(docs))
        # Assign monotonic synthetic scores so downstream callers keep consistent tuple types.
        n = len(indices)
        return [
            (docs[idx][0], round((n - rank) / max(n, 1), 4))
            for rank, idx in enumerate(indices[:top_k])
        ]

    @staticmethod
    def _parse_indices(raw: str, num_docs: int) -> list[int]:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = [int(m) for m in re.findall(r"\d+", raw)]
        seen: set[int] = set()
        valid: list[int] = []
        for item in parsed:
            if isinstance(item, int) and 0 <= item < num_docs and item not in seen:
                seen.add(item)
                valid.append(item)
        # Preserve original order for any unmentioned indices as fallback.
        for idx in range(num_docs):
            if idx not in seen:
                valid.append(idx)
        return valid
