"""Retrieval evaluation metrics (Recall@k, MRR) for Persian RAG."""

from __future__ import annotations


def recall_at_k(retrieved_ids: list[str], gold_id: str, k: int) -> float:
    """Return 1.0 if gold_id appears in the top-k retrieved_ids, else 0.0.

    Args:
        retrieved_ids: Ranked list of document IDs returned by a retriever.
        gold_id: Ground-truth context ID for the question.
        k: Cutoff rank (must be >= 1).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    return 1.0 if gold_id in retrieved_ids[:k] else 0.0


def reciprocal_rank(retrieved_ids: list[str], gold_id: str) -> float:
    """Return 1 / rank (1-indexed) of gold_id in retrieved_ids, or 0.0 if absent."""
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id == gold_id:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(results: list[tuple[list[str], str]]) -> float:
    """Compute Mean Reciprocal Rank (MRR) across (retrieved_ids, gold_id) pairs."""
    if not results:
        return 0.0
    return sum(reciprocal_rank(retrieved_ids, gold_id) for retrieved_ids, gold_id in results) / len(
        results
    )
