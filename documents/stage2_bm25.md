# Stage 2 — BM25 Baseline & Retrieval Evaluation

## Setup

- **Corpus:** 1,103 unique contexts from `Gholamreza/pquad` (`validation` split), deduplicated by SHA-1 hash.
- **Queries:** 5,995 answerable `validation` questions (`is_impossible=False` excluded).
- **Retriever:** `BM25Okapi` (`rank-bm25==0.2.2`) with `normalize_text()` + regex tokenization (`[\w\u200c]+`) that strips punctuation while preserving intra-word ZWNJ.

## Results

| Metric | Value |
| :--- | :---: |
| `Recall@1` | `0.9174` |
| `Recall@5` | `0.9847` |
| `MRR` | `0.9451` |
| Index time | `354.2 ms` |
| Query latency (`p50` / `p95`) | `4.13 ms` / `9.59 ms` |

## Key Observations

1. **Strong lexical baseline:** BM25 achieves `0.9174` `Recall@1` and `0.9847` `Recall@5` at ~4 ms median latency because PQuAD reading-comprehension questions share high keyword/entity overlap with their source Wikipedia paragraphs, and the `validation` corpus is compact (1,103 passages).
2. **Next stress test:** In Stage 3, we will benchmark dense embeddings (`multilingual-e5-base`, `bge-m3`) on the same split, and also inspect failure cases (~8.3% missed at rank 1) where lexical overlap is weak or ambiguous.

## Reproducibility

- Metrics: `src/persian_rag/eval/metrics.py` (`tests/test_metrics.py`)
- Retriever: `src/persian_rag/rag/bm25.py` (`tests/test_bm25.py`)
- Runner & output: `scripts/eval_bm25.py` → `experiments/stage2_bm25.json`
