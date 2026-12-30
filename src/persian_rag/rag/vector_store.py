"""In-memory NumPy cosine-similarity vector index with disk caching."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class VectorIndex:
    """Exact cosine-similarity index over L2-normalized document vectors."""

    def __init__(
        self,
        doc_ids: list[str],
        texts: list[str],
        matrix: np.ndarray,
        metadatas: list[dict[str, object]] | None = None,
    ) -> None:
        resolved_meta = list(metadatas) if metadatas is not None else [{} for _ in doc_ids]
        if (
            len(doc_ids) != len(texts)
            or len(doc_ids) != matrix.shape[0]
            or len(doc_ids) != len(resolved_meta)
        ):
            raise ValueError("doc_ids, texts, metadatas, and matrix row count must match")
        self.doc_ids = doc_ids
        self.texts = texts
        self.metadatas = resolved_meta
        self.matrix = matrix.astype(np.float32, copy=False)

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        """Return top_k (doc_id, cosine_score) pairs sorted descending."""
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if not self.doc_ids:
            return []
        k = min(top_k, len(self.doc_ids))
        # Vectors are L2-normalized at embed time, so dot product equals cosine similarity.
        scores = self.matrix @ query_vec.astype(np.float32, copy=False)
        if k == len(self.doc_ids):
            top_idx = np.argsort(-scores)
        else:
            part_idx = np.argpartition(-scores, k - 1)[:k]
            top_idx = part_idx[np.argsort(-scores[part_idx])]
        return [(self.doc_ids[int(i)], float(scores[int(i)])) for i in top_idx]

    def save(self, directory: Path) -> None:
        """Persist vectors and document metadata to disk for reuse."""
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.matrix)
        meta = [
            {"doc_id": doc_id, "text": text, "metadata": meta_dict}
            for doc_id, text, meta_dict in zip(
                self.doc_ids, self.texts, self.metadatas, strict=True
            )
        ]
        (directory / "docs.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> VectorIndex:
        """Load cached vectors and document metadata from disk."""
        matrix = np.load(directory / "vectors.npy")
        meta = json.loads((directory / "docs.json").read_text(encoding="utf-8"))
        doc_ids = [item["doc_id"] for item in meta]
        texts = [item["text"] for item in meta]
        # Default to empty dicts so v1.0.0 caches without per-doc metadata keep loading.
        metadatas = [dict(item.get("metadata") or {}) for item in meta]
        return cls(doc_ids=doc_ids, texts=texts, matrix=matrix, metadatas=metadatas)
