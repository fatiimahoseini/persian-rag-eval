"""Unit tests for dense embedders and VectorIndex."""

from pathlib import Path

import httpx
import numpy as np

from persian_rag.rag.embedders import GeminiEmbedder, OllamaEmbedder
from persian_rag.rag.vector_store import VectorIndex


def test_vector_index_search_and_persistence(tmp_path: Path) -> None:
    doc_ids = ["d1", "d2", "d3"]
    texts = ["first", "second", "third"]
    matrix = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.6, 0.8],
        ],
        dtype=np.float32,
    )
    index = VectorIndex(doc_ids, texts, matrix)
    hits = index.search(np.array([1.0, 0.0], dtype=np.float32), top_k=2)
    assert hits[0][0] == "d1"
    assert hits[1][0] == "d3"

    index.save(tmp_path)
    loaded = VectorIndex.load(tmp_path)
    assert loaded.doc_ids == doc_ids
    assert loaded.search(np.array([0.0, 1.0], dtype=np.float32), top_k=1)[0][0] == "d2"


def test_ollama_embedder_normalizes_vectors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0]]})

    embedder = OllamaEmbedder(model="bge-m3")
    embedder._client = httpx.Client(transport=httpx.MockTransport(handler))
    vec = embedder.embed_query("سلام")
    assert np.isclose(np.linalg.norm(vec), 1.0)
    assert np.allclose(vec, [0.6, 0.8], atol=1e-5)


def test_ollama_embedder_bypasses_proxy_for_localhost() -> None:
    local_emb = OllamaEmbedder(base_url="http://localhost:11434")
    remote_emb = OllamaEmbedder(base_url="https://ollama.example.com")
    assert local_emb._client.trust_env is False
    assert remote_emb._client.trust_env is True


def test_gemini_embedder_uses_header_and_task_type() -> None:
    captured_headers: dict[str, str] = {}
    captured_task_types: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        import json

        body = json.loads(request.content.decode("utf-8"))
        captured_task_types.extend(r["taskType"] for r in body["requests"])
        return httpx.Response(200, json={"embeddings": [{"values": [0.0, 5.0]}]})

    embedder = GeminiEmbedder(api_key="test-key", model="gemini-embedding-001")
    embedder._client = httpx.Client(
        transport=httpx.MockTransport(handler),
        headers={"x-goog-api-key": "test-key"},
    )
    vec = embedder.embed_query("پایتخت ایران")
    assert captured_headers.get("x-goog-api-key") == "test-key"
    assert captured_task_types == ["RETRIEVAL_QUERY"]
    assert np.allclose(vec, [0.0, 1.0], atol=1e-5)
