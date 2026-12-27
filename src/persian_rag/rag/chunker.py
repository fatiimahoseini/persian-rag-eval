"""Overlapping word-window chunker for long Persian passages."""

from __future__ import annotations

from dataclasses import dataclass

from persian_rag.rag.normalize import normalize_text


@dataclass(frozen=True)
class Chunk:
    """A text chunk linked back to its parent document ID."""

    chunk_id: str
    parent_id: str
    text: str


def chunk_text(text: str, max_words: int = 150, overlap_words: int = 30) -> list[str]:
    """Split text into overlapping word windows after Persian normalization.

    Returns a single-element list if the text fits within max_words.
    """
    if max_words < 1:
        raise ValueError(f"max_words must be >= 1, got {max_words}")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError(f"overlap_words must satisfy 0 <= overlap < max_words ({max_words})")

    normalized = normalize_text(text)
    if not normalized:
        return []

    words = normalized.split()
    if len(words) <= max_words:
        return [normalized]

    step = max_words - overlap_words
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        chunks.append(" ".join(window))
        if start + max_words >= len(words):
            break
    return chunks


def chunk_corpus(
    docs: list[tuple[str, str]],
    max_words: int = 150,
    overlap_words: int = 30,
) -> list[Chunk]:
    """Chunk a list of (doc_id, text) pairs into Chunk objects with parent links."""
    out: list[Chunk] = []
    for doc_id, text in docs:
        pieces = chunk_text(text, max_words=max_words, overlap_words=overlap_words)
        for idx, piece in enumerate(pieces):
            out.append(Chunk(chunk_id=f"{doc_id}#{idx}", parent_id=doc_id, text=piece))
    return out
