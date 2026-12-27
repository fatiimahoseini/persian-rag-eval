# Stage 7 — Final Holdout Evaluation (`test` Split) & Release

## Final Holdout Retrieval (`6,088` Answerable Queries / `1,059` Unique Contexts)

Evaluated on the previously untouched `Gholamreza/pquad` `test` split:

| Method | Recall@1 | Recall@5 | MRR |
| :--- | :---: | :---: | :---: |
| `BM25Okapi` | `0.9223` | `0.9870` | `0.9494` |
| Dense (`ollama/bge-m3`) | `0.8513` | `0.9709` | `0.9026` |
| **Hybrid RRF (`BM25 + bge-m3`)** | **`0.9238`** | **`0.9918`** | **`0.9528`** |

## Grounded Generation & Abstention (`test` Slice, `seed=42`, `gemini-2.5-flash`)

- **Answerable (`20` queries):** `Exact Match = 0.6500`, `Token F1 = 0.8356`
- **Unanswerable (`15` queries):** `Abstention Accuracy = 1.0000` (`15/15` refused without hallucination)

## Production Readiness

- Added optional `CrossEncoderReranker` (supporting base models + merged LoRA adapters via `merge_and_unload()`) under `[project.optional-dependencies] rerank` and `Dockerfile` `INSTALL_RERANKER` build arg.
- Finalized `README.md` with full validation + holdout test benchmarks, Colab rationale, and Docker instructions.
- Results saved in `experiments/stage7_test_holdout.json`.
