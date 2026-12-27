# Stage 4 — Hybrid Search, Reranking, and Grounded QA (MVP)

## 1. Hybrid Search (BM25 + `bge-m3` via RRF)

Evaluated on all **5,995 answerable `validation` queries** over **1,103 unique contexts**:

| Method | Recall@1 | Recall@5 | MRR |
| :--- | :---: | :---: | :---: |
| `BM25Okapi` (Baseline) | `0.9174` | `0.9847` | `0.9451` |
| `ollama/bge-m3` (Dense) | `0.8469` | `0.9730` | `0.8999` |
| **Hybrid RRF (`[1.0, 1.0]`, k=60)** | `0.9151` | **`0.9912`** | **`0.9483`** |
| **Hybrid RRF (`[1.5, 1.0]`, k=60)** | `0.9154` | `0.9892` | `0.9476` |

Fusing lexical and dense rankings pushed `Recall@5` to **99.12%** and improved overall `MRR` to **0.9483**.

## 2. Reranking & End-to-End QA Evaluation (MVP Slice)

Evaluated with `seed=42` on **25 answerable** + **15 unanswerable** `validation` queries using `gemini-2.5-flash`:

| Metric | Value | Notes |
| :--- | :---: | :--- |
| Pre-rerank Hybrid `Recall@1` / `MRR` | `0.9200` / `0.9500` | On the 25-query slice (`Recall@5 = 1.0`) |
| Post-`GeminiListwiseReranker` `Recall@1` / `MRR` | `0.8800` / `0.9233` | `-0.04` drop + `6.28 s` p50 latency |
| **Exact Match (EM)** | `0.4400` | Generative phrasing vs exact extractive span |
| **Token F1** | **`0.7954`** | Strong Persian answer overlap |
| **Abstention Accuracy ("نمی‌دانم")** | **`0.8667`** | 13/15 unanswerable queries refused cleanly |
| Generator Latency (`p50` / `p95`) | `5.81 s` / `10.72 s` | `20,619` input / `929` output tokens (40 calls) |

## Key Takeaways

1. **Measure every component:** Using a general-purpose LLM (`gemini-2.5-flash`) as a listwise reranker over 15 truncated passages *hurt* `Recall@1` (`0.92 -> 0.88`) and added `6.28 s` latency. Therefore, `/ask` keeps `rerank=false` by default until we fine-tune a dedicated Cross-Encoder in Stage 5.
2. **Abstention works:** Prompting with strict grounding + JSON schema achieved `86.67%` abstention on unanswerable PQuAD questions.

## 3. Dedicated Cross-Encoder Reranking (`BAAI/bge-reranker-v2-m3` via Colab T4 GPU)

Evaluated on all **5,995 validation queries** using the top-15 Hybrid RRF candidates (`notebooks/stage4_bge_reranker_colab.ipynb`):

| Stage | Recall@1 | Recall@5 | MRR | Rerank Latency (`p50` / `p95`) |
| :--- | :---: | :---: | :---: | :---: |
| Before rerank (Hybrid RRF) | `0.9151` | `0.9912` | `0.9483` | — |
| **After `BAAI/bge-reranker-v2-m3`** | **`0.9738`** | **`0.9972`** | **`0.9847`** | `168.32 ms` / `205.97 ms` |

Switching from a general LLM listwise reranker (`0.8800` R@1, `6.28 s`) to a dedicated multilingual Cross-Encoder boosted `Recall@1` by **`+5.87 pp`** over Hybrid RRF (`0.9151 -> 0.9738`) and pushed `Recall@5` to **`99.72%`** at `168 ms` median GPU latency.

## Reproducibility

- Modules: `src/persian_rag/rag/{chunker,hybrid,reranker,generate,http_utils}.py`, `src/persian_rag/eval/qa_metrics.py`
- API: `src/persian_rag/api/app.py` (`POST /search`, `POST /ask`)
- Scripts & outputs: `scripts/eval_hybrid.py` → `experiments/stage4_hybrid_rrf.json`, `scripts/eval_mvp.py` → `experiments/stage4_mvp.json`
- Colab reranker export & notebook: `scripts/export_rerank_candidates.py` → `notebooks/stage4_bge_reranker_colab.ipynb` → `experiments/stage4_bge_reranker.json`
