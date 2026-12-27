"""Hybrid search combining lexical (BM25) and dense retrieval via Reciprocal Rank Fusion."""

from __future__ import annotations

from persian_rag.rag.bm25 import BM25Retriever
from persian_rag.rag.embedders import Embedder
from persian_rag.rag.vector_store import VectorIndex


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]],
    rrf_k: int = 60,
    top_k: int = 5,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked (doc_id, score) lists using weighted Reciprocal Rank Fusion.

    RRF uses ranks rather than raw scores, avoiding calibration issues between
    unbounded BM25 scores and bounded cosine similarities.
    """
    if rrf_k < 1:
        raise ValueError(f"rrf_k must be >= 1, got {rrf_k}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")

    w_list = weights if weights is not None else [1.0] * len(ranked_lists)
    fused_scores: dict[str, float] = {}

    for weight, hits in zip(w_list, ranked_lists, strict=True):
        for rank, (doc_id, _) in enumerate(hits, start=1):
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + weight * (1.0 / (rrf_k + rank))

    sorted_hits = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    return sorted_hits[:top_k]


class HybridRetriever:
    """Combines BM25Retriever and VectorIndex candidates via RRF."""

    def __init__(
        self,
        bm25: BM25Retriever,
        vector_index: VectorIndex,
        embedder: Embedder,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> None:
        self.bm25 = bm25
        self.vector_index = vector_index
        self.embedder = embedder
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def retrieve(
        self, query: str, top_k: int = 5, query_vec: object | None = None
    ) -> list[tuple[str, float]]:
        """Retrieve top_k fused (doc_id, rrf_score) hits for a raw text query."""
        fetch_k = max(self.candidate_k, top_k)
        bm25_hits = self.bm25.retrieve(query, top_k=fetch_k)
        q_vec = query_vec if query_vec is not None else self.embedder.embed_query(query)
        dense_hits = self.vector_index.search(q_vec, top_k=fetch_k)
        return reciprocal_rank_fusion([bm25_hits, dense_hits], rrf_k=self.rrf_k, top_k=top_k)
