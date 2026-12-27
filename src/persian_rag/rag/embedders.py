"""Swappable embedding providers (local Ollama and Google Gemini API)."""

from __future__ import annotations

import time
from typing import Protocol
from urllib.parse import urlparse

import httpx
import numpy as np

from persian_rag.rag.normalize import normalize_text


def _is_local_url(url: str) -> bool:
    """Return True for loopback hosts so local services bypass system HTTP proxies."""
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize rows to unit L2 norm so dot product equals cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class Embedder(Protocol):
    """Common interface for dense embedding providers."""

    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_queries(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class OllamaEmbedder:
    """Dense embedder backed by a local Ollama server (/api/embed)."""

    def __init__(
        self,
        model: str = "bge-m3",
        base_url: str = "http://localhost:11434",
        batch_size: int = 32,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.name = f"ollama/{model}"
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        # Bypass Windows/env HTTP proxies for local Ollama to avoid 502 proxy errors.
        self._client = httpx.Client(timeout=timeout, trust_env=not _is_local_url(self.base_url))

    def _post_batch(self, batch: list[str]) -> list[list[float]]:
        delay = 1.0
        for attempt in range(3):
            resp = self._client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": batch, "truncate": True},
            )
            if resp.status_code < 500:
                resp.raise_for_status()
                return resp.json()["embeddings"]
            if attempt < 2:
                time.sleep(delay)
                delay *= 2
        # Fall back to single-item requests on repeated 500s to isolate transient batch glitches.
        if len(batch) > 1:
            out: list[list[float]] = []
            for item in batch:
                out.extend(self._post_batch([item]))
            return out

        # Ollama's FP16 GPU runner for bge-m3 can emit NaN on rare inputs; retry on CPU.
        fallback_payloads = [
            {"model": self.model, "input": batch, "truncate": True, "options": {"num_gpu": 0}},
            {"model": self.model, "input": [batch[0].replace("\u200c", "")], "truncate": True},
        ]
        for payload in fallback_payloads:
            fb_resp = self._client.post(f"{self.base_url}/api/embed", json=payload)
            if fb_resp.status_code == 200:
                return fb_resp.json()["embeddings"]

        raise httpx.HTTPStatusError(
            f"Ollama /api/embed failed ({resp.status_code}): {resp.text}",
            request=resp.request,
            response=resp,
        )

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        all_vecs: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [normalize_text(t) or " " for t in texts[start : start + self.batch_size]]
            all_vecs.extend(self._post_batch(batch))
        return _l2_normalize(np.asarray(all_vecs, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed_batch(texts)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed_batch(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_batch([text])[0]


class GeminiEmbedder:
    """Dense embedder backed by Google Gemini batchEmbedContents REST API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        batch_size: int = 50,
        timeout: float = 60.0,
        max_retries: int = 6,
        inter_batch_delay: float = 1.5,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiEmbedder")
        self.api_key = api_key
        self.model = model
        self.name = f"gemini/{model}"
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.inter_batch_delay = inter_batch_delay
        self._endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
        )
        # Pass API key via header so it never appears in URLs or server logs.
        self._client = httpx.Client(
            timeout=timeout,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        )

    def _post_with_retry(self, payload: dict) -> dict:
        delay = 15.0
        for attempt in range(self.max_retries):
            try:
                resp = self._client.post(self._endpoint, json=payload)
            except httpx.TransportError:
                if attempt < self.max_retries - 1:
                    time.sleep(5.0)
                    continue
                raise
            if resp.status_code == 429 and attempt < self.max_retries - 1:
                if "per day" in resp.text.lower():
                    raise RuntimeError(
                        "Gemini embedding daily free-tier quota exceeded (1,000 items/day)."
                    )
                retry_after = resp.headers.get("Retry-After")
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else delay
                time.sleep(min(wait_s, 65.0))
                delay = min(delay * 2, 65.0)
                continue
            if resp.status_code in (500, 502, 503, 504) and attempt < self.max_retries - 1:
                time.sleep(5.0)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError("Exceeded max retries for Gemini batchEmbedContents")

    def _embed_with_task(self, texts: list[str], task_type: str) -> np.ndarray:
        all_vecs: list[list[float]] = []
        model_path = f"models/{self.model}"
        for start in range(0, len(texts), self.batch_size):
            batch = [normalize_text(t) or " " for t in texts[start : start + self.batch_size]]
            payload = {
                "requests": [
                    {
                        "model": model_path,
                        "content": {"parts": [{"text": text}]},
                        "taskType": task_type,
                    }
                    for text in batch
                ]
            }
            data = self._post_with_retry(payload)
            all_vecs.extend(item["values"] for item in data["embeddings"])
            if start + self.batch_size < len(texts) and self.inter_batch_delay > 0:
                time.sleep(self.inter_batch_delay)
        return _l2_normalize(np.asarray(all_vecs, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed_with_task(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed_with_task(texts, task_type="RETRIEVAL_QUERY")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed_with_task([text], task_type="RETRIEVAL_QUERY")[0]
