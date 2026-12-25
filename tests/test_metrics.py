"""Unit tests for retrieval evaluation metrics."""

import pytest

from persian_rag.eval.metrics import mean_reciprocal_rank, recall_at_k, reciprocal_rank


def test_recall_at_k() -> None:
    retrieved = ["d1", "d2", "d3"]
    assert recall_at_k(retrieved, "d1", k=1) == 1.0
    assert recall_at_k(retrieved, "d3", k=1) == 0.0
    assert recall_at_k(retrieved, "d3", k=3) == 1.0
    assert recall_at_k(retrieved, "d9", k=5) == 0.0


def test_recall_at_k_invalid_k() -> None:
    with pytest.raises(ValueError):
        recall_at_k(["d1"], "d1", k=0)


def test_reciprocal_rank() -> None:
    retrieved = ["d1", "d2", "d3"]
    assert reciprocal_rank(retrieved, "d1") == 1.0
    assert reciprocal_rank(retrieved, "d2") == 0.5
    assert reciprocal_rank(retrieved, "d3") == pytest.approx(1.0 / 3.0)
    assert reciprocal_rank(retrieved, "d9") == 0.0


def test_mean_reciprocal_rank() -> None:
    results = [
        (["d1", "d2"], "d1"),  # 1.0
        (["d1", "d2"], "d2"),  # 0.5
        (["d1", "d2"], "d9"),  # 0.0
    ]
    assert mean_reciprocal_rank(results) == pytest.approx(0.5)
    assert mean_reciprocal_rank([]) == 0.0
