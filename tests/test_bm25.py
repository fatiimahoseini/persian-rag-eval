"""Unit tests for BM25 lexical retriever."""

from persian_rag.rag.bm25 import BM25Retriever, tokenize_fa


def test_tokenize_fa_strips_punctuation_and_normalizes() -> None:
    assert tokenize_fa("كتاب، در تهران (۱۴۰۳) می‌ماند!") == [
        "کتاب",
        "در",
        "تهران",
        "1403",
        "می\u200cماند",
    ]


def test_bm25_retriever_ranks_relevant_doc_first() -> None:
    docs = [
        ("d1", "پایتخت کشور ایران شهر تهران است."),
        ("d2", "باشگاه فوتبال آرسنال در شمال شهر لندن قرار دارد."),
        ("d3", "زبان برنامه‌نویسی پایتون برای هوش مصنوعی استفاده می‌شود."),
    ]
    retriever = BM25Retriever(docs)
    results = retriever.retrieve("پایتخت ایران کجاست؟", top_k=2)
    assert len(results) == 2
    assert results[0][0] == "d1"
