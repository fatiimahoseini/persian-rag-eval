"""Unit tests for overlapping word-window chunking."""

import pytest

from persian_rag.rag.chunker import chunk_corpus, chunk_text


def test_chunk_text_short_text_returns_single_normalized_chunk() -> None:
    chunks = chunk_text("سلام   دنیا")
    assert chunks == ["سلام دنیا"]


def test_chunk_text_splits_with_overlap() -> None:
    words = [f"w{i}" for i in range(10)]
    text = " ".join(words)
    chunks = chunk_text(text, max_words=4, overlap_words=1)
    assert chunks == [
        "w0 w1 w2 w3",
        "w3 w4 w5 w6",
        "w6 w7 w8 w9",
    ]


def test_chunk_text_validates_params() -> None:
    with pytest.raises(ValueError):
        chunk_text("سلام", max_words=0)
    with pytest.raises(ValueError):
        chunk_text("سلام", max_words=5, overlap_words=5)


def test_chunk_corpus_preserves_parent_ids() -> None:
    docs = [("d1", " ".join(f"k{i}" for i in range(6)))]
    chunks = chunk_corpus(docs, max_words=4, overlap_words=1)
    assert [(c.chunk_id, c.parent_id) for c in chunks] == [
        ("d1#0", "d1"),
        ("d1#1", "d1"),
    ]
