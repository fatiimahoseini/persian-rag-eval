"""Run Stage 4 Hybrid (BM25 + Dense RRF) retrieval evaluation on PQuAD validation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from persian_rag.config import get_settings
from persian_rag.eval.metrics import mean_reciprocal_rank, recall_at_k
from persian_rag.rag.bm25 import BM25Retriever
from persian_rag.rag.dataset import load_validation_corpus_and_queries
from persian_rag.rag.hybrid import reciprocal_rank_fusion
from persian_rag.rag.vector_store import VectorIndex


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def evaluate_rrf_config(
    bm25: BM25Retriever,
    vector_index: VectorIndex,
    query_matrix: np.ndarray,
    eval_queries: list[tuple[str, str]],
    candidate_k: int,
    rrf_k: int,
    weights: list[float],
) -> dict:
    """Evaluate a single RRF configuration using cached dense query vectors."""
    r1_scores: list[float] = []
    r5_scores: list[float] = []
    mrr_pairs: list[tuple[list[str], str]] = []
    latencies_ms: list[float] = []

    for i, (question, gold_id) in enumerate(eval_queries):
        t0 = time.perf_counter()
        bm25_hits = bm25.retrieve(question, top_k=candidate_k)
        dense_hits = vector_index.search(query_matrix[i], top_k=candidate_k)
        fused = reciprocal_rank_fusion(
            [bm25_hits, dense_hits], rrf_k=rrf_k, top_k=5, weights=weights
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        retrieved_ids = [doc_id for doc_id, _ in fused]
        r1_scores.append(recall_at_k(retrieved_ids, gold_id, k=1))
        r5_scores.append(recall_at_k(retrieved_ids, gold_id, k=5))
        mrr_pairs.append((retrieved_ids, gold_id))

    latencies_ms.sort()
    n = len(eval_queries)
    return {
        "weights": weights,
        "candidate_k": candidate_k,
        "rrf_k": rrf_k,
        "recall_at_1": round(sum(r1_scores) / n, 4),
        "recall_at_5": round(sum(r5_scores) / n, 4),
        "mrr": round(mean_reciprocal_rank(mrr_pairs), 4),
        "fusion_plus_bm25_p50_ms": round(_percentile(latencies_ms, 0.50), 2),
        "fusion_plus_bm25_p95_ms": round(_percentile(latencies_ms, 0.95), 2),
    }


def main() -> None:
    settings = get_settings()
    root = Path(__file__).resolve().parents[1]
    cache_dir = settings.data_dir / "cache" / "ollama_bge_m3"
    experiments_dir = root / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)

    doc_ids, texts, eval_queries = load_validation_corpus_and_queries(settings.data_dir)
    bm25 = BM25Retriever(list(zip(doc_ids, texts, strict=True)))
    vector_index = VectorIndex.load(cache_dir)
    query_matrix = np.load(cache_dir / "query_vectors.npy")

    # Compare equal RRF fusion vs BM25-weighted fusion (since BM25 outperformed bge-m3 alone).
    runs = [
        evaluate_rrf_config(
            bm25,
            vector_index,
            query_matrix,
            eval_queries,
            candidate_k=20,
            rrf_k=60,
            weights=[1.0, 1.0],
        ),
        evaluate_rrf_config(
            bm25,
            vector_index,
            query_matrix,
            eval_queries,
            candidate_k=20,
            rrf_k=60,
            weights=[1.5, 1.0],
        ),
    ]

    result = {
        "stage": "stage4_hybrid_rrf",
        "dataset": "Gholamreza/pquad",
        "split": "validation",
        "corpus_size": len(doc_ids),
        "num_queries": len(eval_queries),
        "dense_provider": "ollama/bge-m3",
        "runs": runs,
    }

    out_path = experiments_dir / "stage4_hybrid_rrf.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
