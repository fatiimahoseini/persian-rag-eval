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

- [ ] **Stage 1 — Data & EDA:** Inspect PQuAD, handle unanswerable questions, and build Persian text normalization.
- [ ] **Stage 2 — BM25 Baseline:** Implement retrieval evaluation (`Recall@1`, `Recall@5`, `MRR`) and log baseline numbers.
- [ ] **Stage 3 — Dense Retrieval:** Benchmark multilingual embeddings and expose an initial FastAPI endpoint.
- [ ] **Stage 4 — Hybrid + Reranker + Generation (MVP):** Chunking, hybrid search, reranking, and grounded answers with citations.
- [ ] **Stage 5 — Fine-tuning:** Fine-tune reranker/embedding on the train split and compare before vs. after.
- [ ] **Stage 6 — Production Backend:** Caching, streaming, structured logging, error handling, tests, and Docker Compose.
- [ ] **Stage 7 — Deployment & Results:** Final benchmark table, demo, and documentation.

## Benchmarks

*Evaluated on `validation` (5,995 answerable queries over 1,103 unique contexts).*

| Stage / Method | Recall@1 | Recall@5 | MRR | p50 Latency |
| :--- | :---: | :---: | :---: | :---: |
| BM25 (Baseline) | 0.9174 | 0.9847 | 0.9451 | 4.13 ms |
| Dense (`ollama/bge-m3`) | 0.8469 | 0.9730 | 0.8999 | 536.9 ms (e2e) / 0.13 ms (search) |
| Dense (`gemini-embedding-001`) | — | — | — | Pending (1,000/day free quota) |
| Hybrid + Reranker (`bge-reranker-v2-m3`) | — | — | — | — |
| Fine-tuned | — | — | — | — |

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
