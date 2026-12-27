"""Hard-negative training sample builder for Cross-Encoder reranker fine-tuning."""

from __future__ import annotations

import random
from dataclasses import dataclass

from persian_rag.rag.bm25 import BM25Retriever


@dataclass(frozen=True)
class RerankPair:
    """Single binary-labeled (query, passage, label) example for BCE fine-tuning."""

    query: str
    passage: str
    label: float


def build_hard_negative_pairs(
    docs: list[tuple[str, str]],
    qa_pairs: list[tuple[str, str]],
    num_negatives: int = 3,
    bm25_top_k: int = 20,
    seed: int = 42,
) -> list[RerankPair]:
    """Create (query, passage, label) pairs using BM25 hard negatives from the same split.

    Args:
        docs: Deduplicated (doc_id, text) corpus strictly from the train split.
        qa_pairs: Answerable (question, gold_doc_id) pairs strictly from the train split.
        num_negatives: Number of hard-negative passages per positive example.
        bm25_top_k: Candidate pool depth from BM25 before filtering out gold_doc_id.
        seed: Random seed for reproducible shuffling.
    """
    if num_negatives < 1:
        raise ValueError(f"num_negatives must be >= 1, got {num_negatives}")

    doc_map = dict(docs)
    bm25 = BM25Retriever(docs)
    rng = random.Random(seed)
    all_doc_ids = [doc_id for doc_id, _ in docs]
    examples: list[RerankPair] = []

    for question, gold_id in qa_pairs:
        gold_text = doc_map.get(gold_id)
        if not gold_text:
            continue

        examples.append(RerankPair(query=question, passage=gold_text, label=1.0))

        # Mine lexically similar wrong passages via BM25 so the reranker learns beyond keywords.
        bm25_hits = bm25.retrieve(question, top_k=bm25_top_k)
        hard_neg_ids = [doc_id for doc_id, _ in bm25_hits if doc_id != gold_id][:num_negatives]

        # Backfill randomly only if the corpus has fewer than num_negatives non-gold docs.
        while len(hard_neg_ids) < num_negatives and len(all_doc_ids) > 1:
            cand = rng.choice(all_doc_ids)
            if cand != gold_id and cand not in hard_neg_ids:
                hard_neg_ids.append(cand)

        for neg_id in hard_neg_ids:
            examples.append(RerankPair(query=question, passage=doc_map[neg_id], label=0.0))

    rng.shuffle(examples)
    return examples
