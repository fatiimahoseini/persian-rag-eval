# Stage 3 — Dense Retrieval & Initial FastAPI Service

## Setup

- **Corpus & Queries:** Same 1,103 unique `validation` contexts and 5,995 answerable queries as Stage 2 (`src/persian_rag/rag/dataset.py`).
- **Local Dense Provider:** `bge-m3` (`1024`-dim) via local Ollama (`/api/embed`), L2-normalized and queried with exact cosine similarity (`src/persian_rag/rag/vector_store.py`).
- **Cloud Dense Provider:** `gemini-embedding-001` via Google Gemini REST API (`batchEmbedContents` with `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types).
- **API:** FastAPI service exposing `GET /health` and `POST /search` (`mode="bm25" | "dense"`) in `src/persian_rag/api/app.py`.

## Results (Validation — 5,995 Answerable Queries)

| Method | Recall@1 | Recall@5 | MRR | p50 Latency |
| :--- | :---: | :---: | :---: | :---: |
| `BM25Okapi` (Baseline) | **`0.9174`** | **`0.9847`** | **`0.9451`** | `4.13 ms` |
| `ollama/bge-m3` (Dense) | `0.8469` | `0.9730` | `0.8999` | `536.9 ms` (e2e) / `0.13 ms` (index search) |

## Key Engineering Findings

1. **Why BM25 beats `bge-m3` alone on PQuAD:** PQuAD questions were authored directly from Wikipedia paragraphs and share strong keyword/entity overlap. Compressing an entire ~120-word paragraph into one 1024-dim vector loses some exact-entity precision, causing a `-7.05 pp` drop in `Recall@1` (though `Recall@5` stays high at `97.30%`). This directly motivates **Hybrid Search + Reranking** in Stage 4.
2. **Real-world Ollama `bge-m3` FP16 NaN edge case:** On rare Persian queries containing ZWNJ, Ollama's GPU FP16 runner emitted `NaN` (`HTTP 500`). Adding a single-item CPU fallback (`options: {"num_gpu": 0}`) resolved it cleanly without altering text normalization.
3. **Gemini Free Tier quota:** `gemini-embedding-001` free tier enforces `1,000` embedded items/day (`embed_content_free_tier_requests`), with 200/1,103 corpus vectors cached so far in `data/cache/gemini_embedding/vectors.partial.npy`. Full evaluation requires ~7,098 items (7+ days on free tier) or evaluating on a smaller subset once the daily quota resets.

## Reproducibility

- Embedders & vector index: `src/persian_rag/rag/embedders.py`, `src/persian_rag/rag/vector_store.py`
- FastAPI app & tests: `src/persian_rag/api/app.py`, `tests/test_api.py`, `tests/test_vector_store.py`
- Results JSON: `experiments/stage3_ollama_bge_m3.json`
