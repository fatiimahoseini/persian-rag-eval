# Persian RAG & Evaluation (`persian-rag-eval`)

An evaluation-first Persian Question Answering (RAG) backend built from scratch on the **PQuAD** dataset—without heavy RAG frameworks. Every retrieval, reranking, fine-tuning, and generation decision is measured quantitatively before shipping.

## Highlights

- **Evaluation-First Progression:** Lexical `BM25` baseline → Dense `bge-m3` → Hybrid `RRF` → Cross-Encoder `BAAI/bge-reranker-v2-m3` → **LoRA Fine-tuning** with BM25 hard negatives (`Recall@1`: `0.9738 → 0.9860`, cutting rank-1 errors by **46.6%**).
- **Persian Text Normalization:** `NFKC` composition (handles decomposed PQuAD Unicode), Arabic/Persian `ی`/`ک` unification, digit normalization, and ZWNJ cleanup.
- **Production FastAPI Backend:** `/health`, `/search`, `/ask`, and SSE streaming `/ask/stream`, bounded `TTLCache`, structured JSON logging with `X-Request-ID`, and `Docker Compose` support.
- **Grounded Answers & Abstention:** Swappable LLM interface (`Gemini 2.5 Flash` / local `Ollama gemma3`) that cites source `doc_id`s and responds `"نمی‌دانم"` when evidence is missing.

## Benchmarks

### 1. Validation Split (`5,995` answerable queries over `1,103` unique contexts)

| Stage / Method | Recall@1 | Recall@5 | MRR | p50 Latency |
| :--- | :---: | :---: | :---: | :---: |
| BM25 (Stage 2 Baseline) | `0.9174` | `0.9847` | `0.9451` | `4.13 ms` |
| Dense (`ollama/bge-m3`, Stage 3) | `0.8469` | `0.9730` | `0.8999` | `536.9 ms` (e2e) / `0.13 ms` (index) |
| Hybrid RRF (`BM25 + bge-m3`, Stage 4) | `0.9151` | `0.9912` | `0.9483` | `7.92 ms` (fusion + BM25) |
| Hybrid + LLM Listwise Reranker (`gemini-2.5-flash`, 25q slice) | `0.8800` | `1.0000` | `0.9233` | `6.28 s` |
| Hybrid + `BAAI/bge-reranker-v2-m3` (Stage 4, Colab T4) | `0.9738` | `0.9972` | `0.9847` | `168.32 ms` (rerank) |
| **Hybrid + LoRA Fine-tuned Reranker (Stage 5, Colab T4)** | **`0.9860`** | **`0.9985`** | **`0.9918`** | `213.25 ms` (unmerged LoRA) |

### 2. Final Holdout Test Split (`6,088` answerable queries over `1,059` unique contexts)

The `test` split remained untouched until Stage 7:

| Method | Recall@1 | Recall@5 | MRR |
| :--- | :---: | :---: | :---: |
| `BM25Okapi` | `0.9223` | `0.9870` | `0.9494` |
| Dense (`ollama/bge-m3`) | `0.8513` | `0.9709` | `0.9026` |
| **Hybrid RRF (`BM25 + bge-m3`)** | **`0.9238`** | **`0.9918`** | **`0.9528`** |

### 3. Grounded Generation & Abstention (`gemini-2.5-flash`)

| Split / Sample | Exact Match | Token F1 | Abstention Accuracy ("نمی‌دانم") |
| :--- | :---: | :---: | :---: |
| `validation` slice (`25` ans + `15` unans) | `0.4400` | `0.7954` | `0.8667` (`13/15`) |
| `test` slice (`20` ans + `15` unans) | `0.6500` | `0.8356` | `1.0000` (`15/15`) |

## Why Cross-Encoder Reranking & LoRA Fine-Tuning Ran on Google Colab

Evaluating and fine-tuning `BAAI/bge-reranker-v2-m3` (568M parameters) requires PyTorch, CUDA, and ~5 GB of model/dependency storage plus a GPU. To keep local development lightweight while maintaining full reproducibility:

- **Colab GPU Execution:** `notebooks/stage4_bge_reranker_colab.ipynb` and `notebooks/stage5_finetune_reranker_colab.ipynb` run directly on Google Colab's T4 GPU using exported Hybrid RRF candidates (`scripts/export_rerank_candidates.py`), keeping local disk/bandwidth usage minimal and saving verified metrics in `experiments/`.
- **Production Integration Included:** The codebase includes `CrossEncoderReranker` (supporting both base models and merged LoRA adapters via `merge_and_unload()`) under the optional `[rerank]` dependency group and Docker build arg `INSTALL_RERANKER=true` so GPU/server deployments can enable it via environment variables.

## Project Structure

```text
persian-rag-eval/
├── src/persian_rag/
│   ├── api/          # FastAPI app, schemas, TTL cache, JSON logging middleware
│   ├── rag/          # normalize, chunker, bm25, embedders, vector_store, hybrid, reranker, generate, training_data
│   ├── eval/         # metrics (Recall@k, MRR) and qa_metrics (EM, Token F1, abstention)
│   └── config.py     # Typed pydantic-settings configuration (.env)
├── scripts/          # EDA, BM25/Dense/Hybrid/MVP/Holdout eval runners & Colab exporter
├── notebooks/        # Colab notebooks for Stage 4 Cross-Encoder & Stage 5 LoRA fine-tuning
├── experiments/      # Reproducible JSON reports from Stages 1–7
├── documents/        # Stage-by-stage engineering writeups
├── tests/            # Pytest suite (38 tests, offline mocked HTTP)
├── Dockerfile
└── docker-compose.yml
```

## Quickstart

Requires **Python 3.12+**, [`uv`](https://docs.astral.sh/uv/), and local [Ollama](https://ollama.com/) (`ollama pull bge-m3`).

```bash
cp .env.example .env   # Add GEMINI_API_KEY (or leave blank to use local Ollama gemma3)
uv sync
uv run ruff check .
uv run pytest
```

Run the API server locally:

```bash
uv run uvicorn persian_rag.api.app:app --reload
```

Or run with **Docker Compose**:

```bash
docker compose up --build
# To bundle torch/transformers/peft for CrossEncoderReranker:
# INSTALL_RERANKER=true docker compose up --build
```

### API Endpoints

- `GET /health` — Service status, loaded index counts, active providers, and cache hit rate.
- `POST /search` — Retrieval (`mode: "bm25" | "dense" | "hybrid"`, `top_k`, `rerank`).
- `POST /ask` — Grounded QA with citations, `"نمی‌دانم"` abstention, and TTL caching.
- `POST /ask/stream` — Server-Sent Events (`retrieval`, `token`, `done`, `error`).

## Dataset Attribution

This project uses the **PQuAD** (Persian Question Answering Dataset), licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

- Original repository: [AUT-NLP/PQuAD](https://github.com/AUT-NLP/PQuAD)
- Hugging Face mirror: `Gholamreza/pquad`
