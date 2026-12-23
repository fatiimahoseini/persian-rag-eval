# Stage 1 — Data Exploration (PQuAD) & Persian Normalization

## Dataset Structure

`Gholamreza/pquad` stores each row in nested SQuAD-v2 format:
`article (title) -> paragraphs (context) -> qas (id, question, is_impossible, answers)`.

Each split was flattened to individual QA pairs for analysis (`test` remains untouched for final evaluation):

| Split | Articles | Unique Contexts | Total Qs | Answerable | Unanswerable | Context Words (p50 / p95 / max) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | 891 | 8,968 | 63,994 | 48,273 | 15,721 (24.57%) | 122 / 185 / 274 |
| `validation` | 120 | 1,103 | 7,976 | 5,995 | 1,981 (24.84%) | 118 / 182 / 256 |
| `test` | 114 | 1,059 | 8,002 | 6,088 | 1,914 (23.92%) | 120 / 187 / 328 |

## Key Findings for RAG Design

1. **Unanswerable questions (~24–25%):** Marked explicitly via `is_impossible: true` and `answers: []`. These are excluded from retrieval recall evaluation and reserved for abstention ("I don't know") evaluation in Stage 4.
2. **Short, focused contexts:** Median context length is ~118–122 words (`max` 256 in `validation`). Initial BM25 and dense baselines can index full paragraphs before testing sub-paragraph chunking.
3. **Unicode quirks in raw text:** Raw PQuAD text contains decomposed characters such as `ا` + combining madda (`\u0627\u0653` instead of `آ`), Arabic Yeh/Kaf variants, and mixed Persian/ASCII digits. `normalize_text()` applies `NFKC` normalization, character unification, digit normalization, and ZWNJ cleanup.

## Reproducibility

- Script: `scripts/eda_pquad.py`
- Metrics output: `experiments/stage1_eda.json`
- Normalizer & tests: `src/persian_rag/rag/normalize.py`, `tests/test_normalize.py` (`6 passed`, `ruff check` clean).
