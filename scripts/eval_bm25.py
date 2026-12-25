"""Run Stage 2 BM25 baseline evaluation on PQuAD validation split."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from datasets import load_dataset

from persian_rag.eval.metrics import mean_reciprocal_rank, recall_at_k
from persian_rag.rag.bm25 import BM25Retriever

VALIDATION_PARQUET = (
    "hf://datasets/Gholamreza/pquad/data/"
    "Validation-00000-of-00001-313a08a303212e2f.parquet"
)


def _context_id(context: str) -> str:
    """Deterministic short ID for a unique context string."""
    return hashlib.sha1(context.encode("utf-8")).hexdigest()[:12]


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    experiments_dir = root / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("parquet", data_files={"validation": VALIDATION_PARQUET})["validation"]

    # Build deduplicated corpus and answerable QA pairs (unanswerable excluded from recall).
    corpus_map: dict[str, str] = {}
    eval_queries: list[tuple[str, str]] = []  # (question, gold_doc_id)

    for article in ds:
        for para in article.get("paragraphs") or []:
            context = para.get("context", "")
            doc_id = _context_id(context)
            corpus_map.setdefault(doc_id, context)
            for qa in para.get("qas") or []:
                is_impossible = bool(qa.get("is_impossible")) or len(qa.get("answers") or []) == 0
                if not is_impossible:
                    eval_queries.append((qa.get("question", ""), doc_id))

    docs = list(corpus_map.items())
    t0 = time.perf_counter()
    retriever = BM25Retriever(docs)
    index_ms = (time.perf_counter() - t0) * 1000.0

    r1_scores: list[float] = []
    r5_scores: list[float] = []
    mrr_pairs: list[tuple[list[str], str]] = []
    latencies_ms: list[float] = []

    for question, gold_id in eval_queries:
        q_start = time.perf_counter()
        hits = retriever.retrieve(question, top_k=5)
        latencies_ms.append((time.perf_counter() - q_start) * 1000.0)

        retrieved_ids = [doc_id for doc_id, _ in hits]
        r1_scores.append(recall_at_k(retrieved_ids, gold_id, k=1))
        r5_scores.append(recall_at_k(retrieved_ids, gold_id, k=5))
        mrr_pairs.append((retrieved_ids, gold_id))

    latencies_ms.sort()
    n = len(eval_queries)
    result = {
        "stage": "stage2_bm25_baseline",
        "dataset": "Gholamreza/pquad",
        "split": "validation",
        "corpus_size": len(docs),
        "num_queries": n,
        "config": {
            "retriever": "BM25Okapi",
            "normalizer": "normalize_text(NFKC, yeh/kaf, digits, zwnj)",
            "top_k": 5,
        },
        "metrics": {
            "recall_at_1": round(sum(r1_scores) / n, 4),
            "recall_at_5": round(sum(r5_scores) / n, 4),
            "mrr": round(mean_reciprocal_rank(mrr_pairs), 4),
            "index_time_ms": round(index_ms, 1),
            "latency_p50_ms": round(_percentile(latencies_ms, 0.50), 2),
            "latency_p95_ms": round(_percentile(latencies_ms, 0.95), 2),
        },
    }

    out_path = experiments_dir / "stage2_bm25.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
