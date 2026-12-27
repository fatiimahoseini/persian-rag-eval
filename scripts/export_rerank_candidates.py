"""Export Hybrid RRF top-k candidates as a compact .json.gz file for Colab reranking."""

from __future__ import annotations

import gzip
import json

import numpy as np

from persian_rag.config import get_settings
from persian_rag.rag.bm25 import BM25Retriever
from persian_rag.rag.dataset import load_validation_corpus_and_queries
from persian_rag.rag.hybrid import reciprocal_rank_fusion
from persian_rag.rag.vector_store import VectorIndex


def main() -> None:
    settings = get_settings()
    cache_dir = settings.data_dir / "cache" / "ollama_bge_m3"
    doc_ids, texts, eval_queries = load_validation_corpus_and_queries(settings.data_dir)

    bm25 = BM25Retriever(list(zip(doc_ids, texts, strict=True)))
    vector_index = VectorIndex.load(cache_dir)
    query_matrix = np.load(cache_dir / "query_vectors.npy")

    docs_map = dict(zip(doc_ids, texts, strict=True))
    queries_out: list[dict] = []

    for i, (question, gold_id) in enumerate(eval_queries):
        bm25_hits = bm25.retrieve(question, top_k=20)
        dense_hits = vector_index.search(query_matrix[i], top_k=20)
        hybrid_hits = reciprocal_rank_fusion([bm25_hits, dense_hits], rrf_k=60, top_k=15)
        queries_out.append(
            {
                "question": question,
                "gold_id": gold_id,
                "candidates": [doc_id for doc_id, _ in hybrid_hits],
            }
        )

    out_path = settings.data_dir / "validation_hybrid_candidates.json.gz"
    payload = json.dumps({"docs": docs_map, "queries": queries_out}, ensure_ascii=False)
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        f.write(payload)

    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported {len(queries_out)} queries and {len(docs_map)} docs to {out_path}")
    print(f"Compressed size: {size_kb:.1f} KB")


if __name__ == "__main__":
    main()
