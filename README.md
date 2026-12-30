# Persian RAG & Evaluation (`persian-rag-eval`)

An evaluation-first Persian Question Answering (RAG) backend and reusable multi-collection platform built from scratch—without heavy RAG frameworks.

- **`v1.0.0` (Benchmark Core):** Scientific evaluation pipeline on the **PQuAD** dataset (`BM25` baseline → dense `bge-m3` → hybrid `RRF` → `BAAI/bge-reranker-v2-m3` → **LoRA fine-tuning** + untouched `test` holdout).
- **`v2.0.0` (Reusable Platform):** Upload your own `.pdf`, `.txt`, and `.md` documents, manage isolated collections alongside the ready-made `pquad-demo` collection, switch LLMs dynamically (`Ollama`, `Gemini`, `OpenAI`/compatible), optionally persist vectors in **Qdrant** via REST, and chat through a built-in RTL Persian web UI (`GET /`).

> **Persian Engineering Case Study:** Read the full walkthrough of Stages 1–7 and `v2.0.0` on [fatiimahoseini.ir/blog/fa/persian-rag-eval-case-study](https://fatiimahoseini.ir/blog/fa/persian-rag-eval-case-study/).

## Web UI Preview

![Persian RAG v2.0 RTL Web UI](documents/ui-preview.jpg)

## Key Findings

- **Strong lexical baseline:** After Persian normalization (`NFKC`, `ی`/`ک` unification, digit and ZWNJ cleanup), `BM25Okapi` reaches `Recall@1 = 0.9174` (`validation`) and `0.9223` (`test`) in ~`4 ms` on PQuAD.
- **Hybrid RRF improves candidate recall:** Combining `BM25` with `ollama/bge-m3` via RRF consistently outperforms both single retrievers on `Recall@5` (`0.9912` val / `0.9918` test) and `MRR` (`0.9483` val / `0.9528` test).
- **LoRA fine-tuning delivers the largest precision gain:** Fine-tuning `BAAI/bge-reranker-v2-m3` with LoRA and BM25 hard negatives lifts `validation` `Recall@1` from `0.9738 → 0.9860` (**46.6%** fewer rank-1 errors across `5,995` queries).
- **Reliable abstention in smoke tests:** Grounded generation (`gemini-2.5-flash`) with strict citation prompts abstained (`"نمی‌دانم"`) on `13/15` (`validation`) and `15/15` (`test`) unanswerable smoke-test queries.

## Highlights

- **Evaluation-First Progression (`v1.0.0`):** Lexical `BM25` baseline → Dense `bge-m3` → Hybrid `RRF` → Cross-Encoder `BAAI/bge-reranker-v2-m3` → **LoRA Fine-tuning** with BM25 hard negatives (`Recall@1`: `0.9738 → 0.9860`, cutting rank-1 errors by **46.6%**).
- **Persian Text Normalization:** `NFKC` composition (handles decomposed PQuAD Unicode), Arabic/Persian `ی`/`ک` unification, digit normalization, and ZWNJ cleanup.
- **Multi-Collection Document Ingestion & OCR (`v2.0.0`):** Parse `.pdf` (`pypdf` + `PyMuPDF` fallback), `.txt` (UTF-8 / CP1256 fallback), and `.md`, with automatic **Vision-LLM OCR** (`Gemini 2.5 Flash` batched or local `Ollama` multimodal) for scanned/image-only Persian PDFs, overlapping chunking with metadata (`filename`, `chunk_idx`, `source`), deterministic deduplication, and isolated indexes under `data/collections/<name>/` (or optional **Qdrant** REST via `VECTOR_STORE=qdrant`).
- **Dynamic Multi-Provider LLM (`v2.0.0`):** Local `Ollama` (with automatic `/api/tags` model discovery), `Google Gemini`, and `OpenAI` / compatible APIs (`OpenRouter`, `Groq`, etc.) with transient per-request API keys (`SecretStr`, never cached or logged).
- **Built-In RTL Web UI (`v2.0.0`):** Zero-build Persian interface styled in Periwinkle & Blush Atelier with Light/Dark mode, fixed-viewport chat layout, Drag & Drop uploads, collection management, provider selector, live SSE streaming, source citations, cache status, and `"نمی‌دانم"` abstention badges.
- **Production FastAPI Backend:** Bounded `TTLCache`, structured JSON logging with `X-Request-ID`, and `Docker Compose` support (API + Qdrant).

## Benchmarks

### 1. Validation Split (`5,995` answerable queries over `1,103` unique contexts)

| Stage / Method | Recall@1 | Recall@5 | MRR | p50 Latency |
| :--- | :---: | :---: | :---: | :---: |
| BM25 (Stage 2 Baseline) | `0.9174` | `0.9847` | `0.9451` | `4.13 ms` |
| Dense (`ollama/bge-m3`, Stage 3) | `0.8469` | `0.9730` | `0.8999` | `536.9 ms` (e2e) / `0.13 ms` (index) |
| Hybrid RRF (`BM25 + bge-m3`, Stage 4) | `0.9151` | `0.9912` | `0.9483` | `7.92 ms` (fusion + BM25) |
| Hybrid + `BAAI/bge-reranker-v2-m3` (Stage 4, Colab T4) | `0.9738` | `0.9972` | `0.9847` | `168.32 ms` (rerank) |
| **Hybrid + LoRA Fine-tuned Reranker (Stage 5, Colab T4)** | **`0.9860`** | **`0.9985`** | **`0.9918`** | `213.25 ms` (unmerged LoRA) |

> **Hardware & latency note:** `BM25`, `Dense`, and `Hybrid` timings were measured locally (CPU + local Ollama), whereas `Cross-Encoder` and `LoRA` reranking timings were measured on a **Google Colab T4 GPU**. Do not compare wall-clock latencies directly across different hardware.
>
> **Excluded small-slice experiment (not directly comparable):** A `25`-query smoke test of `Hybrid + LLM Listwise Reranker` (`gemini-2.5-flash`) scored `Recall@1 = 0.8800`, `Recall@5 = 1.0000`, `MRR = 0.9233`, with `p50 = 6.28 s`. It was ruled out for production due to high latency and lower rank-1 accuracy.

#### Why `BM25` Outperforms Zero-Shot Dense (`bge-m3`) on PQuAD

On PQuAD, questions frequently share exact named entities, dates, and Persian surface tokens with their gold Wikipedia paragraph, and the validation corpus is relatively compact (`1,103` unique paragraphs). Once `NFKC` and Persian character normalization remove surface mismatches, exact lexical matching (`BM25`) has a natural edge over zero-shot multilingual dense embeddings served via Ollama. However, `bge-m3` recovers paraphrased and semantically related passages that `BM25` misses—which is why **Hybrid RRF** outperforms both on `Recall@5` (`0.9912`) and `MRR` (`0.9483`), feeding stronger candidate sets into the Cross-Encoder reranker.

### 2. Final Holdout Test Split (`6,088` answerable queries over `1,059` unique contexts)

The `test` split remained untouched until Stage 7. Holdout evaluation currently covers the local retrieval stack; evaluating the Colab-trained LoRA reranker checkpoint on `test` is tracked in [Limitations](#limitations).

| Method | Recall@1 | Recall@5 | MRR |
| :--- | :---: | :---: | :---: |
| `BM25Okapi` | `0.9223` | `0.9870` | `0.9494` |
| Dense (`ollama/bge-m3`) | `0.8513` | `0.9709` | `0.9026` |
| **Hybrid RRF (`BM25 + bge-m3`)** | **`0.9238`** | **`0.9918`** | **`0.9528`** |

### 3. Grounded Generation & Abstention — Small-Slice Smoke Test (`gemini-2.5-flash`)

> **Statistical caveat:** These slices (`25+15` on `validation`, `20+15` on `test`) are quota-bounded **smoke tests** (Gemini free tier), not full-split benchmarks. The Exact Match gap between `0.4400` and `0.6500` reflects small-sample variance rather than a meaningful split difference.

| Split / Sample | Exact Match | Token F1 | Abstention Accuracy ("نمی‌دانم") |
| :--- | :---: | :---: | :---: |
| `validation` smoke test (`25` ans + `15` unans) | `0.4400` | `0.7954` | `0.8667` (`13/15`) |
| `test` smoke test (`20` ans + `15` unans) | `0.6500` | `0.8356` | `1.0000` (`15/15`) |

## Limitations

- **Single extractive dataset:** PQuAD is extractive Wikipedia QA. Multi-hop reasoning, conversational queries, or specialized domain corpora can shift the balance between lexical (`BM25`) and dense (`bge-m3`) retrieval.
- **Reranker & LoRA holdout gap:** Cross-Encoder and LoRA fine-tuning metrics are currently reported on `validation` (`5,995` queries) only; running the LoRA checkpoint on the untouched `test` split (Colab T4) is the next planned benchmark update.
- **Small generation sample:** Generation EM, Token F1, and abstention metrics are small-slice smoke tests (`35–40` queries), not statistically powered full-split evaluations.
- **Local embedding footprint & OCR quotas:** Dense/hybrid retrieval defaults to local Ollama (`bge-m3`). Vision-LLM OCR for scanned PDFs depends on Gemini free-tier RPM quotas or local Ollama vision throughput.

## Why Cross-Encoder Reranking & LoRA Fine-Tuning Ran on Google Colab

Evaluating and fine-tuning `BAAI/bge-reranker-v2-m3` (568M parameters) requires PyTorch, CUDA, and ~5 GB of model/dependency storage plus a GPU. To keep local development lightweight while maintaining full reproducibility:

- **Colab GPU Execution:** `notebooks/stage4_bge_reranker_colab.ipynb` and `notebooks/stage5_finetune_reranker_colab.ipynb` run directly on Google Colab's T4 GPU using exported Hybrid RRF candidates (`scripts/export_rerank_candidates.py`), keeping local disk/bandwidth usage minimal and saving verified metrics in `experiments/`.
- **Production Integration Included:** The codebase includes `CrossEncoderReranker` (supporting both base models and merged LoRA adapters via `merge_and_unload()`) under the optional `[rerank]` dependency group and Docker build arg `INSTALL_RERANKER=true` so GPU/server deployments can enable it via environment variables.

## Project Structure

```text
persian-rag-eval/
├── src/persian_rag/
│   ├── api/
│   │   ├── static/index.html   # Zero-build RTL Persian Web UI (GET /)
│   │   ├── app.py              # FastAPI endpoints, SSE streaming, dynamic providers
│   │   ├── cache.py            # Bounded thread-safe TTLCache
│   │   ├── logging_utils.py    # Structured JSON logging + X-Request-ID
│   │   └── schemas.py          # Pydantic request/response schemas
│   ├── rag/                    # normalize, chunker, ingest, ocr, collections, bm25, embedders,
│   │                           # vector_store, qdrant_store, hybrid, reranker, generate, training_data
│   ├── eval/                   # metrics (Recall@k, MRR) and qa_metrics (EM, Token F1, abstention)
│   └── config.py               # Typed pydantic-settings configuration (.env)
├── scripts/                    # EDA, BM25/Dense/Hybrid/MVP/Holdout eval runners & Colab exporter
├── notebooks/                  # Colab notebooks for Stage 4 Cross-Encoder & Stage 5 LoRA fine-tuning
├── experiments/                # Reproducible JSON reports from Stages 1–7
├── documents/                  # Stage-by-stage engineering writeups & UI preview screenshot
├── tests/                      # Pytest suite (73 tests, offline mocked HTTP)
├── Dockerfile
└── docker-compose.yml          # FastAPI API + optional Qdrant vector database
```

## Quickstart

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/). Local [Ollama](https://ollama.com/) (`ollama pull bge-m3`) is only needed for **dense / hybrid** retrieval and local LLMs.

> **Lightweight try (no Ollama required):** Run `uv run pytest` completely offline (all `73` tests mock external HTTP calls), or start `uvicorn` and chat in **BM25 mode** over `pquad-demo` using a Gemini or OpenAI API key entered in the Web UI.

```bash
cp .env.example .env   # Optional: add GEMINI_API_KEY / OPENAI_API_KEY or VECTOR_STORE=qdrant
uv sync
uv run ruff check .
uv run pytest
```

Run the API server & RTL Web UI locally:

```bash
uv run uvicorn persian_rag.api.app:app --reload
# Open http://localhost:8000/ for the Persian Web UI (or /docs for OpenAPI Swagger)
```

Or run with **Docker Compose** (API + Qdrant):

```bash
docker compose up --build
# Enable Qdrant backend:
# VECTOR_STORE=qdrant docker compose up --build
# To bundle torch/transformers/peft for CrossEncoderReranker:
# INSTALL_RERANKER=true docker compose up --build
```

### API Endpoints

- `GET /` — Built-in RTL Persian Web UI (collections, Drag & Drop upload, LLM picker, live streaming chat).
- `GET /health` — Service status, active vector store, collection count, providers, and cache hit rate.
- `GET /collections` — List `pquad-demo` and user collections with document counts and source filenames.
- `DELETE /collections/{name}` — Delete a user collection (`pquad-demo` is protected).
- `POST /ingest` — Upload `.pdf`, `.txt`, or `.md` files (`multipart/form-data`) into a collection with chunking, embedding, and optional Vision-LLM OCR (`ocr=true`, `Gemini` / `Ollama`) for scanned PDFs.
- `GET /providers/ollama/models` — Auto-discover models installed on local or custom Ollama (`/api/tags`).
- `POST /search` — Collection-scoped retrieval (`mode: "bm25" | "dense" | "hybrid"`, `top_k`, `rerank`).
- `POST /ask` — Grounded QA with citations, `"نمی‌دانم"` abstention, dynamic LLM overrides, and TTL caching.
- `POST /ask/stream` — Server-Sent Events (`retrieval`, `token`, `done`, `error`) with live streaming and `cached` status.

## License & Dataset Attribution

- **Code:** Released under the [MIT License](LICENSE).
- **Dataset:** This project uses the **PQuAD** (Persian Question Answering Dataset), licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

- Original repository: [AUT-NLP/PQuAD](https://github.com/AUT-NLP/PQuAD)
- Hugging Face mirror: `Gholamreza/pquad`
