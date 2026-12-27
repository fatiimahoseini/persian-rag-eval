"""Unit tests for FastAPI retrieval (/search) and grounded QA (/ask) endpoints."""

import httpx
import numpy as np
from fastapi.testclient import TestClient

from persian_rag.api.app import RetrievalState, create_app
from persian_rag.rag.bm25 import BM25Retriever
from persian_rag.rag.generate import GenerationResult
from persian_rag.rag.vector_store import VectorIndex


class _FakeEmbedder:
    name = "fake/embedder"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 2), dtype=np.float32)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 2), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)


class _FakeReranker:
    name = "fake/reranker"

    def rerank(
        self, query: str, docs: list[tuple[str, str]], top_k: int = 5
    ) -> list[tuple[str, float]]:
        return [(doc_id, 0.99 - i * 0.1) for i, (doc_id, _) in enumerate(docs[:top_k])]


class _FakeGenerator:
    name = "fake/llm"

    def generate(self, question: str, contexts: list[tuple[str, str]]) -> GenerationResult:
        return GenerationResult(
            answer="تهران",
            citations=[contexts[0][0]] if contexts else [],
            abstained=False,
            model=self.name,
        )

    def generate_stream(self, question: str, contexts: list[tuple[str, str]]):
        yield "تهران "
        yield "است."


def _make_client() -> TestClient:
    docs = [
        ("d1", "تهران پایتخت ایران است."),
        ("d2", "لندن پایتخت بریتانیا است."),
    ]
    state = RetrievalState(
        doc_texts=dict(docs),
        bm25=BM25Retriever(docs),
        vector_index=VectorIndex(
            doc_ids=["d1", "d2"],
            texts=[docs[0][1], docs[1][1]],
            matrix=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        ),
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        generator=_FakeGenerator(),
    )
    return TestClient(create_app(state))


def test_health_endpoint() -> None:
    with _make_client() as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["bm25_docs"] == 2
    assert data["dense_docs"] == 2
    assert data["dense_provider"] == "fake/embedder"
    assert data["reranker_provider"] == "fake/reranker"
    assert data["generator_provider"] == "fake/llm"


def test_search_bm25_dense_and_hybrid_with_rerank() -> None:
    with _make_client() as client:
        bm25_resp = client.post(
            "/search", json={"query": "پایتخت ایران", "top_k": 1, "mode": "bm25"}
        )
        dense_resp = client.post(
            "/search", json={"query": "پایتخت ایران", "top_k": 1, "mode": "dense"}
        )
        hybrid_resp = client.post(
            "/search",
            json={"query": "پایتخت ایران", "top_k": 1, "mode": "hybrid", "rerank": True},
        )

    assert bm25_resp.status_code == 200
    assert bm25_resp.json()["hits"][0]["doc_id"] == "d1"

    assert dense_resp.status_code == 200
    assert dense_resp.json()["hits"][0]["doc_id"] == "d1"

    assert hybrid_resp.status_code == 200
    assert hybrid_resp.json()["reranked"] is True
    assert hybrid_resp.json()["hits"][0]["doc_id"] == "d1"


def test_ask_endpoint_returns_grounded_answer_and_citations() -> None:
    with _make_client() as client:
        resp1 = client.post("/ask", json={"query": "پایتخت ایران کجاست؟", "top_k": 2})
        resp2 = client.post("/ask", json={"query": "پایتخت ایران کجاست؟", "top_k": 2})

    assert resp1.status_code == 200
    assert "X-Request-ID" in resp1.headers
    data = resp1.json()
    assert data["answer"] == "تهران"
    assert data["citations"] == ["d1"]
    assert data["abstained"] is False
    assert data["cached"] is False
    assert data["model"] == "fake/llm"

    assert resp2.status_code == 200
    assert resp2.json()["cached"] is True


def test_ask_stream_emits_sse_events() -> None:
    with _make_client() as client:
        resp = client.post("/ask/stream", json={"query": "پایتخت ایران کجاست؟", "top_k": 1})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    assert "event: retrieval" in body
    assert "event: token" in body
    assert "event: done" in body
    assert "تهران" in body


def test_search_dense_returns_502_when_embedder_fails() -> None:
    class _FailingEmbedder(_FakeEmbedder):
        def embed_query(self, text: str) -> np.ndarray:
            raise httpx.ConnectError("Ollama unreachable")

    docs = [("d1", "تهران پایتخت ایران است.")]
    state = RetrievalState(
        doc_texts=dict(docs),
        bm25=BM25Retriever(docs),
        vector_index=VectorIndex(
            doc_ids=["d1"],
            texts=[docs[0][1]],
            matrix=np.array([[1.0, 0.0]], dtype=np.float32),
        ),
        embedder=_FailingEmbedder(),
    )
    with TestClient(create_app(state)) as client:
        resp = client.post("/search", json={"query": "تهران", "mode": "dense"})
    assert resp.status_code == 502
    assert "Embedding backend error" in resp.json()["detail"]
