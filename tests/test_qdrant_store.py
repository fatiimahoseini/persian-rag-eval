"""Unit tests for QdrantVectorStore REST client and CollectionStore integration."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from persian_rag.rag.collections import CollectionStore
from persian_rag.rag.ingest import ingest_bytes
from persian_rag.rag.qdrant_store import QdrantVectorIndex, QdrantVectorStore, _point_id


class _FakeEmbedder:
    name = "fake/qdrant-embed"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = [[1.0, 0.0] if "تهران" in t else [0.0, 1.0] for t in texts]
        return np.array(vecs, dtype=np.float32)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self.embed_documents(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def test_qdrant_store_ensure_upsert_search_list_delete() -> None:
    existing_collections: set[str] = set()
    stored_points: dict[str, list[dict]] = {}
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        path = request.url.path

        if request.method == "GET" and path == "/collections":
            items = [{"name": n} for n in sorted(existing_collections)]
            return httpx.Response(200, json={"result": {"collections": items}})

        if path.startswith("/collections/") and path.endswith("/points/search"):
            col_name = path.split("/")[2]
            pts = stored_points.get(col_name, [])
            return httpx.Response(
                200,
                json={
                    "result": [
                        {"id": p["id"], "score": 0.95 - i * 0.1, "payload": p["payload"]}
                        for i, p in enumerate(pts)
                    ]
                },
            )

        if request.method == "PUT" and path.endswith("/points"):
            col_name = path.split("/")[2]
            body = json.loads(request.content.decode())
            stored_points.setdefault(col_name, []).extend(body["points"])
            return httpx.Response(200, json={"status": "ok"})

        if path.startswith("/collections/"):
            col_name = path.split("/")[2]
            if request.method == "GET":
                return httpx.Response(200 if col_name in existing_collections else 404)
            if request.method == "PUT":
                existing_collections.add(col_name)
                return httpx.Response(200, json={"result": True})
            if request.method == "DELETE":
                if col_name not in existing_collections:
                    return httpx.Response(404)
                existing_collections.remove(col_name)
                stored_points.pop(col_name, None)
                return httpx.Response(200, json={"result": True})

        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = QdrantVectorStore(base_url="http://localhost:6333", client=client)

    # First ensure creates collection (404 -> PUT); second skips PUT (200).
    store.ensure_collection("docs", vector_size=2)
    store.ensure_collection("docs", vector_size=2)
    assert calls.count(("PUT", "/collections/docs")) == 1
    assert store.list_collections() == ["docs"]

    vecs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    store.upsert(
        "docs",
        doc_ids=["abc#0", "abc#1"],
        texts=["تهران", "شیراز"],
        vectors=vecs,
        metadatas=[{"filename": "a.txt"}, {"filename": "b.txt"}],
    )
    assert stored_points["docs"][0]["id"] == _point_id("abc#0")
    assert stored_points["docs"][0]["payload"]["doc_id"] == "abc#0"

    hits = store.search("docs", np.array([1.0, 0.0], dtype=np.float32), top_k=2)
    assert hits[0][0] == "abc#0"
    assert pytest.approx(hits[0][1], abs=1e-4) == 0.95

    store.delete_collection("docs")
    store.delete_collection("docs")  # 404 is ignored
    assert store.list_collections() == []


def test_qdrant_store_sets_api_key_header() -> None:
    store = QdrantVectorStore(base_url="https://qdrant.example.com", api_key="secret-qdrant")
    try:
        assert store._client.headers.get("api-key") == "secret-qdrant"
        assert store._client.trust_env is True
    finally:
        store.close()


def test_collection_store_with_qdrant_adapter(tmp_path: Path) -> None:
    upserted: list[str] = []
    deleted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path.startswith("/collections/"):
            return httpx.Response(404)
        if request.method == "PUT" and path.endswith("/points"):
            body = json.loads(request.content.decode())
            upserted.extend(p["payload"]["doc_id"] for p in body["points"])
            return httpx.Response(200, json={"status": "ok"})
        if request.method == "PUT" and path.startswith("/collections/"):
            return httpx.Response(200, json={"result": True})
        if request.method == "POST" and path.endswith("/points/search"):
            return httpx.Response(
                200,
                json={"result": [{"id": "u1", "score": 0.91, "payload": {"doc_id": upserted[0]}}]},
            )
        if request.method == "DELETE" and path.startswith("/collections/"):
            deleted.append(path.split("/")[2])
            return httpx.Response(200, json={"result": True})
        return httpx.Response(404)

    qdrant = QdrantVectorStore(client=httpx.Client(transport=httpx.MockTransport(handler)))
    col_store = CollectionStore(tmp_path / "collections", qdrant=qdrant)
    chunks = ingest_bytes("تهران پایتخت ایران است.".encode(), "geo.txt")

    added = col_store.add_chunks("geo-qdrant", chunks, _FakeEmbedder())
    assert added == 1
    assert upserted == [chunks[0].doc_id]

    dense_idx = col_store.get("geo-qdrant").get_dense_index()
    assert isinstance(dense_idx, QdrantVectorIndex)
    assert dense_idx.search(np.array([1.0, 0.0], dtype=np.float32), top_k=1) == [
        (chunks[0].doc_id, 0.91)
    ]

    col_store.delete("geo-qdrant")
    assert deleted == ["geo-qdrant"]
    assert not (tmp_path / "collections" / "geo-qdrant").exists()
