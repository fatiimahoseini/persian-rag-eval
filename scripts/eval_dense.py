"""Run Stage 3 dense retrieval evaluation (Ollama bge-m3 & Gemini) on PQuAD validation."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from persian_rag.config import get_settings
from persian_rag.eval.metrics import mean_reciprocal_rank, recall_at_k
from persian_rag.rag.dataset import load_validation_corpus_and_queries
from persian_rag.rag.embedders import Embedder, GeminiEmbedder, OllamaEmbedder
from persian_rag.rag.vector_store import VectorIndex


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def _embed_resumable(
    texts: list[str],
    embed_fn,
    partial_path: Path,
    chunk_size: int = 200,
) -> np.ndarray:
    """Embed texts in resumable chunks so transient network drops never lose progress."""
    done_chunks: list[np.ndarray] = []
    start_idx = 0
    if partial_path.exists():
        existing = np.load(partial_path)
        start_idx = int(existing.shape[0])
        if start_idx > 0:
            done_chunks.append(existing)
            print(f"  Resuming from {start_idx}/{len(texts)} cached vectors...")

    partial_path.parent.mkdir(parents=True, exist_ok=True)
    for idx in range(start_idx, len(texts), chunk_size):
        chunk = texts[idx : idx + chunk_size]
        vecs = embed_fn(chunk)
        done_chunks.append(vecs)
        combined = np.vstack(done_chunks)
        np.save(partial_path, combined)
        print(f"  Embedded {combined.shape[0]}/{len(texts)}")

    result = np.vstack(done_chunks) if done_chunks else np.empty((0, 0), dtype=np.float32)
    partial_path.unlink(missing_ok=True)
    return result


def evaluate_provider(
    provider_key: str,
    embedder: Embedder,
    doc_ids: list[str],
    texts: list[str],
    eval_queries: list[tuple[str, str]],
    cache_root: Path,
    experiments_dir: Path,
    latency_sample_size: int = 30,
) -> dict:
    """Embed (with disk cache), evaluate all validation queries, and measure latency."""
    cache_dir = cache_root / provider_key
    vectors_path = cache_dir / "vectors.npy"
    query_vecs_path = cache_dir / "query_vectors.npy"

    if vectors_path.exists() and (cache_dir / "docs.json").exists():
        print(f"[{provider_key}] Loading cached corpus index from {cache_dir}")
        index = VectorIndex.load(cache_dir)
        index_time_s = 0.0
    else:
        print(f"[{provider_key}] Embedding {len(texts)} unique contexts...")
        t0 = time.perf_counter()
        doc_matrix = _embed_resumable(
            texts, embedder.embed_documents, cache_dir / "vectors.partial.npy"
        )
        index_time_s = time.perf_counter() - t0
        index = VectorIndex(doc_ids=doc_ids, texts=texts, matrix=doc_matrix)
        index.save(cache_dir)

    questions = [q for q, _ in eval_queries]
    if query_vecs_path.exists():
        print(f"[{provider_key}] Loading cached query embeddings from {query_vecs_path}")
        query_matrix = np.load(query_vecs_path)
    else:
        print(f"[{provider_key}] Embedding {len(questions)} validation queries in batches...")
        query_matrix = _embed_resumable(
            questions,
            embedder.embed_queries,
            cache_dir / "query_vectors.partial.npy",
            chunk_size=250,
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(query_vecs_path, query_matrix)

    r1_scores: list[float] = []
    r5_scores: list[float] = []
    mrr_pairs: list[tuple[list[str], str]] = []
    search_latencies_ms: list[float] = []

    for i, (_, gold_id) in enumerate(eval_queries):
        t_s = time.perf_counter()
        hits = index.search(query_matrix[i], top_k=5)
        search_latencies_ms.append((time.perf_counter() - t_s) * 1000.0)
        retrieved_ids = [doc_id for doc_id, _ in hits]
        r1_scores.append(recall_at_k(retrieved_ids, gold_id, k=1))
        r5_scores.append(recall_at_k(retrieved_ids, gold_id, k=5))
        mrr_pairs.append((retrieved_ids, gold_id))

    # Measure real single-query end-to-end latency (embed_query + index.search) on a fixed sample.
    rng = random.Random(42)
    sample_questions = rng.sample(questions, k=min(latency_sample_size, len(questions)))
    e2e_latencies_ms: list[float] = []
    for q in sample_questions:
        t_q = time.perf_counter()
        q_vec = embedder.embed_query(q)
        index.search(q_vec, top_k=5)
        e2e_latencies_ms.append((time.perf_counter() - t_q) * 1000.0)

    search_latencies_ms.sort()
    e2e_latencies_ms.sort()
    n = len(eval_queries)

    result = {
        "stage": f"stage3_dense_{provider_key}",
        "dataset": "Gholamreza/pquad",
        "split": "validation",
        "corpus_size": len(doc_ids),
        "num_queries": n,
        "embedding_dim": int(index.matrix.shape[1]),
        "config": {
            "provider": embedder.name,
            "normalizer": "normalize_text(NFKC, yeh/kaf, digits, zwnj)",
            "similarity": "cosine (L2-normalized dot product)",
            "top_k": 5,
            "latency_sample_size": len(sample_questions),
        },
        "metrics": {
            "recall_at_1": round(sum(r1_scores) / n, 4),
            "recall_at_5": round(sum(r5_scores) / n, 4),
            "mrr": round(mean_reciprocal_rank(mrr_pairs), 4),
            "index_embed_time_s": round(index_time_s, 2),
            "search_only_p50_ms": round(_percentile(search_latencies_ms, 0.50), 3),
            "e2e_latency_p50_ms": round(_percentile(e2e_latencies_ms, 0.50), 1),
            "e2e_latency_p95_ms": round(_percentile(e2e_latencies_ms, 0.95), 1),
        },
    }

    out_path = experiments_dir / f"stage3_{provider_key}.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[{provider_key}] Saved results to {out_path}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate dense embeddings on PQuAD validation.")
    parser.add_argument(
        "--provider",
        choices=["ollama", "gemini", "all"],
        default="all",
        help="Which embedding provider to evaluate.",
    )
    args = parser.parse_args()

    settings = get_settings()
    root = Path(__file__).resolve().parents[1]
    cache_root = settings.data_dir / "cache"
    experiments_dir = root / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)

    doc_ids, texts, eval_queries = load_validation_corpus_and_queries(settings.data_dir)

    if args.provider in ("ollama", "all"):
        ollama_embedder = OllamaEmbedder(
            model=settings.ollama_embed_model,
            base_url=settings.ollama_base_url,
        )
        evaluate_provider(
            "ollama_bge_m3",
            ollama_embedder,
            doc_ids,
            texts,
            eval_queries,
            cache_root,
            experiments_dir,
        )

    if args.provider in ("gemini", "all"):
        gemini_embedder = GeminiEmbedder(
            api_key=settings.gemini_api_key,
            model=settings.gemini_embed_model,
        )
        evaluate_provider(
            "gemini_embedding",
            gemini_embedder,
            doc_ids,
            texts,
            eval_queries,
            cache_root,
            experiments_dir,
        )


if __name__ == "__main__":
    main()
