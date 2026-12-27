"""Unit tests for Reciprocal Rank Fusion and HybridRetriever."""

from persian_rag.rag.hybrid import reciprocal_rank_fusion


def test_rrf_boosts_documents_appearing_high_in_both_lists() -> None:
    bm25_hits = [("d1", 10.0), ("d2", 8.0), ("d3", 5.0)]
    dense_hits = [("d2", 0.95), ("d4", 0.90), ("d1", 0.80)]

    fused = reciprocal_rank_fusion([bm25_hits, dense_hits], rrf_k=60, top_k=3)
    # d2 is rank 2 + rank 1 -> 1/62 + 1/61 > d1 (rank 1 + rank 3 -> 1/61 + 1/63).
    assert [doc_id for doc_id, _ in fused] == ["d2", "d1", "d4"]


def test_rrf_respects_weights() -> None:
    bm25_hits = [("d1", 10.0), ("d2", 5.0)]
    dense_hits = [("d2", 0.95), ("d1", 0.50)]

    fused = reciprocal_rank_fusion(
        [bm25_hits, dense_hits], rrf_k=60, top_k=2, weights=[2.0, 1.0]
    )
    assert fused[0][0] == "d1"
