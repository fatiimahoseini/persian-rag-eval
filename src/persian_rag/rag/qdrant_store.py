"""Lightweight Qdrant REST client using httpx (no heavy SDK dependency)."""

from __future__ import annotations

import uuid

import httpx
import numpy as np

from persian_rag.rag.embedders import _is_local_url


def _point_id(doc_id: str) -> str:
    """Convert arbitrary chunk IDs (e.g. 'abcd1234#0') into deterministic UUIDv5 IDs."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"persian-rag:{doc_id}"))


class QdrantVectorStore:
    """Minimal REST client for Qdrant v1.x collections and cosine vector search."""

    def __init__(
        self,
        base_url: str = "http://localhost:6333",
        api_key: str = "",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key and not api_key.startswith("your-"):
            headers["api-key"] = api_key

        if client is None:
            self._client = httpx.Client(
                timeout=timeout,
                trust_env=not _is_local_url(self.base_url),
                headers=headers,
            )
            self._owns_client = True
        else:
            self._client = client
            self._owns_client = False

    def ensure_collection(self, name: str, vector_size: int) -> None:
        """Create a cosine-distance collection if it does not already exist."""
        url = f"{self.base_url}/collections/{name}"
        resp = self._client.get(url)
        if resp.status_code == 200:
            return
        if resp.status_code != 404:
            resp.raise_for_status()

        create_resp = self._client.put(
            url,
            json={"vectors": {"size": vector_size, "distance": "Cosine"}},
        )
        create_resp.raise_for_status()

    def upsert(
        self,
        name: str,
        doc_ids: list[str],
        texts: list[str],
        vectors: np.ndarray,
        metadatas: list[dict[str, object]] | None = None,
        batch_size: int = 128,
    ) -> None:
        """Upsert L2-normalized vectors and document payloads into Qdrant in batches."""
        if not doc_ids:
            return
        if len(doc_ids) != len(texts) or len(doc_ids) != vectors.shape[0]:
            raise ValueError("doc_ids, texts, and vectors row count must match")

        resolved_meta = metadatas if metadatas is not None else [{} for _ in doc_ids]
        if len(resolved_meta) != len(doc_ids):
            raise ValueError("metadatas length must match doc_ids length")

        self.ensure_collection(name, vector_size=int(vectors.shape[1]))
        url = f"{self.base_url}/collections/{name}/points?wait=true"

        for start in range(0, len(doc_ids), batch_size):
            end = start + batch_size
            points = [
                {
                    "id": _point_id(doc_id),
                    "vector": vec.astype(np.float32).tolist(),
                    "payload": {"doc_id": doc_id, "text": text, "metadata": meta},
                }
                for doc_id, text, vec, meta in zip(
                    doc_ids[start:end],
                    texts[start:end],
                    vectors[start:end],
                    resolved_meta[start:end],
                    strict=True,
                )
            ]
            resp = self._client.put(url, json={"points": points})
            resp.raise_for_status()

    def search(self, name: str, query_vec: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        """Return top_k (doc_id, cosine_score) hits from a Qdrant collection."""
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        resp = self._client.post(
            f"{self.base_url}/collections/{name}/points/search",
            json={
                "vector": query_vec.astype(np.float32).tolist(),
                "limit": top_k,
                "with_payload": True,
            },
        )
        resp.raise_for_status()
        results = resp.json().get("result") or []
        hits: list[tuple[str, float]] = []
        for item in results:
            payload = item.get("payload") or {}
            doc_id = str(payload.get("doc_id") or item["id"])
            hits.append((doc_id, float(item["score"])))
        return hits

    def delete_collection(self, name: str) -> None:
        """Delete a collection from Qdrant, ignoring 404 if already removed."""
        resp = self._client.delete(f"{self.base_url}/collections/{name}")
        if resp.status_code == 404:
            return
        resp.raise_for_status()

    def list_collections(self) -> list[str]:
        """List existing collection names from Qdrant."""
        resp = self._client.get(f"{self.base_url}/collections")
        resp.raise_for_status()
        raw = (resp.json().get("result") or {}).get("collections") or []
        return [str(item["name"]) for item in raw if item.get("name")]

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


class QdrantVectorIndex:
    """Search adapter matching VectorIndex.search() so HybridRetriever works unchanged."""

    def __init__(
        self,
        store: QdrantVectorStore,
        collection_name: str,
        doc_ids: list[str],
    ) -> None:
        self.store = store
        self.collection_name = collection_name
        self.doc_ids = list(doc_ids)

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if not self.doc_ids:
            return []
        return self.store.search(self.collection_name, query_vec, top_k=top_k)
