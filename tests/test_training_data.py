"""Unit tests for Stage 5 BM25 hard-negative training data builder."""

from persian_rag.rag.training_data import build_hard_negative_pairs


def test_build_hard_negative_pairs_excludes_gold_from_negatives() -> None:
    docs = [
        ("d1", "تهران پایتخت کشور ایران است."),
        ("d2", "پایتخت کشور فرانسه شهر پاریس است."),
        ("d3", "پایتخت کشور آلمان شهر برلین است."),
        ("d4", "باشگاه فوتبال آرسنال در لندن است."),
    ]
    qa_pairs = [("پایتخت ایران کجاست؟", "d1")]

    pairs = build_hard_negative_pairs(docs, qa_pairs, num_negatives=2, seed=42)
    positives = [p for p in pairs if p.label == 1.0]
    negatives = [p for p in pairs if p.label == 0.0]

    assert len(positives) == 1
    assert positives[0].passage == docs[0][1]
    assert len(negatives) == 2
    assert all(neg.passage != docs[0][1] for neg in negatives)
