"""Unit tests for Stage 3 FastAPI retrieval endpoints."""

import httpx
import numpy as np
from fastapi.testclient import TestClient

from persian_rag.api.app import RetrievalState, create_app
from persian_rag.rag.bm25 import BM25Retriever
from persian_rag.rag.vector_store import VectorIndex


class _FakeEmbedder:
    name = "fake/embedder"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 2), dtype=np.float32)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 2), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)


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


def test_search_bm25_and_dense() -> None:
    with _make_client() as client:
        bm25_resp = client.post(
            "/search", json={"query": "پایتخت ایران", "top_k": 1, "mode": "bm25"}
        )
        dense_resp = client.post(
            "/search", json={"query": "پایتخت ایران", "top_k": 1, "mode": "dense"}
        )

    assert bm25_resp.status_code == 200
    assert bm25_resp.json()["hits"][0]["doc_id"] == "d1"

    assert dense_resp.status_code == 200
    assert dense_resp.json()["hits"][0]["doc_id"] == "d1"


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
