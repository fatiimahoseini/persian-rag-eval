"""BM25 lexical retriever with Persian normalization and tokenization."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from persian_rag.rag.normalize import normalize_text

# Match Unicode word characters plus intra-word ZWNJ (e.g., "می‌شود") while dropping punctuation.
_TOKEN_RE = re.compile(r"[\w\u200c]+")


def tokenize_fa(text: str) -> list[str]:
    """Normalize Persian text and split into lexical tokens without punctuation."""
    normalized = normalize_text(text)
    if not normalized:
        return []
    return _TOKEN_RE.findall(normalized)


class BM25Retriever:
    """In-memory BM25Okapi retriever over (doc_id, text) pairs."""

    def __init__(self, docs: list[tuple[str, str]]) -> None:
        if not docs:
            raise ValueError("docs must not be empty")
        self.doc_ids = [doc_id for doc_id, _ in docs]
        tokenized_corpus = [tokenize_fa(text) for _, text in docs]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Return top_k (doc_id, score) pairs sorted by descending BM25 score."""
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        scores = self._bm25.get_scores(tokenize_fa(query))
        # Sort indices by score descending and slice top_k.
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in ranked_indices]
