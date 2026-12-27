# Persian RAG & Evaluation (`persian-rag-eval`)

An evaluation-first Persian Question Answering (RAG) backend built from scratch on the **PQuAD** dataset—without heavy RAG frameworks. Every retrieval and generation change is measured quantitatively (Recall@k, MRR, EM/F1, latency, and cost) before moving forward.

## Goals

- Build a clean, production-ready Persian retrieval & QA service using **FastAPI**, **PostgreSQL (`pgvector`) / Qdrant**, and **Docker Compose**.
- Compare retrieval strategies systematically: **BM25** baseline → **Dense Embeddings** (`BAAI/bge-m3`, `intfloat/multilingual-e5-base`) → **Hybrid Search** → **Reranking** (`BAAI/bge-reranker-v2-m3`) → **Fine-tuning**.
- Keep generation behind a swappable LLM interface, including abstention ("I don't know") testing on unanswerable questions.

## Project Structure

```text
persian-rag-eval/
├── src/persian_rag/
│   ├── api/          # FastAPI routes, schemas, and service layer
│   ├── rag/          # Persian normalization, ingestion, retrieval, reranking, generation
│   └── eval/         # Retrieval & QA metrics (Recall@k, MRR, EM, F1) and eval runner
├── scripts/          # CLI scripts for EDA, indexing, and running evaluations
├── experiments/      # Reproducible experiment configs and measured results
├── documents/        # Public architecture notes and stage summaries
├── notebooks/        # Exploratory data analysis notebooks
├── tests/            # Pytest test suite
└── pyproject.toml    # Project metadata, uv dependencies, ruff & pytest config
```

## Roadmap

- [x] **Stage 1 — Data & EDA:** Inspect PQuAD, handle unanswerable questions, and build Persian text normalization.
- [x] **Stage 2 — BM25 Baseline:** Implement retrieval evaluation (`Recall@1`, `Recall@5`, `MRR`) and log baseline numbers.
- [x] **Stage 3 — Dense Retrieval:** Benchmark `bge-m3` embeddings and expose an initial FastAPI endpoint.
- [x] **Stage 4 — Hybrid + Reranker + Generation (MVP):** Chunking, hybrid RRF search, API reranking ablation, and grounded `/ask` answers with citations & abstention.
- [x] **Stage 5 — Fine-tuning:** LoRA fine-tuned `BAAI/bge-reranker-v2-m3` on `train` with BM25 hard negatives (`Recall@1`: `0.9738 -> 0.9860`).
- [ ] **Stage 6 — Production Backend:** Caching, streaming, structured logging, error handling, tests, and Docker Compose.
- [ ] **Stage 7 — Deployment & Results:** Final benchmark table, demo, and documentation.

## Benchmarks

*Evaluated on `validation` (5,995 answerable queries over 1,103 unique contexts).*

| Stage / Method | Recall@1 | Recall@5 | MRR | p50 Latency |
| :--- | :---: | :---: | :---: | :---: |
| BM25 (Baseline) | 0.9174 | 0.9847 | 0.9451 | 4.13 ms |
| Dense (`ollama/bge-m3`) | 0.8469 | 0.9730 | 0.8999 | 536.9 ms (e2e) / 0.13 ms (search) |
| Dense (`gemini-embedding-001`) | — | — | — | Pending (1,000/day free quota) |
| Hybrid RRF (`BM25 + bge-m3`) | 0.9151 | 0.9912 | 0.9483 | 7.92 ms (fusion+BM25) |
| Hybrid + LLM Reranker (`gemini-2.5-flash`, 25q slice) | 0.8800 (vs 0.9200 pre) | 1.0000 | 0.9233 | 6.28 s |
| **Hybrid + `BAAI/bge-reranker-v2-m3` (T4 GPU)** | `0.9738` | `0.9972` | `0.9847` | 168.32 ms (rerank) |
| **Hybrid + LoRA Fine-tuned Reranker (Stage 5)** | **0.9860** | **0.9985** | **0.9918** | 213.25 ms (unmerged LoRA) |

### Stage 4 End-to-End QA (MVP Slice: 25 Answerable + 15 Unanswerable, `gemini-2.5-flash`)

- **Token F1:** `0.7954` · **Exact Match:** `0.4400` · **Abstention Accuracy ("نمی‌دانم"):** `0.8667`
- **Avg Tokens / Request:** `~515` input / `~23` output · **Gen p50 Latency:** `5.81 s`

## Quickstart

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check .
uv run pytest
```

## Dataset Attribution

This project uses the **PQuAD** (Persian Question Answering Dataset), licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

- Original repository: [AUT-NLP/PQuAD](https://github.com/AUT-NLP/PQuAD)
- Hugging Face mirror: `Gholamreza/pquad`
