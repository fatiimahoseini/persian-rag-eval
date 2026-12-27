# Stage 5 — LoRA Fine-Tuning Reranker with BM25 Hard Negatives

## Training Setup (Strict No-Leakage)

- **Base Model:** `BAAI/bge-reranker-v2-m3`
- **Adapter:** `LoRA` (`r=8`, `alpha=16`, `dropout=0.05`, `target_modules=["query", "value"]`, `modules_to_save=["classifier"]`)
- **Dataset:** Strictly PQuAD **`train`** split (`4,000` sampled answerable questions, `seed=42`)
- **Hard Negative Mining:** `3` BM25 hard negatives per question (`16,000` labeled `(query, passage)` pairs), trained with `BCEWithLogitsLoss(pos_weight=3.0)` for `1` epoch (`lr=2e-4`, cosine schedule, `575.2 s` on Colab T4 GPU).

## Results (Validation — All 5,995 Queries)

| Reranker | Recall@1 | Recall@5 | MRR | Rerank Latency (`p50` / `p95`) |
| :--- | :---: | :---: | :---: | :---: |
| Base `BAAI/bge-reranker-v2-m3` (Stage 4) | `0.9738` | `0.9972` | `0.9847` | `168.32 ms` / `205.97 ms` |
| **LoRA Fine-tuned (Stage 5)** | **`0.9860`** | **`0.9985`** | **`0.9918`** | `213.25 ms` / `256.48 ms` |

## Key Engineering Takeaways

1. **46.6% relative error reduction at Rank 1:** Rank-1 error rate dropped from `2.62%` (`1 - 0.9738`) to `1.40%` (`1 - 0.9860`), even with only `4,000` of `48,273` training questions and `1` epoch.
2. **Latency note:** Running unmerged PEFT LoRA layers during inference added `~45 ms` p50 overhead (`168.32 ms -> 213.25 ms`); calling `model.merge_and_unload()` before production serving eliminates that overhead.

## Reproducibility

- Hard-negative builder & tests: `src/persian_rag/rag/training_data.py`, `tests/test_training_data.py`
- Colab training & eval notebook: `notebooks/stage5_finetune_reranker_colab.ipynb`
- Results JSON: `experiments/stage5_finetuned_reranker.json`
