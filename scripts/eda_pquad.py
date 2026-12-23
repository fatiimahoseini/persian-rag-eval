"""Load and inspect the Gholamreza/pquad dataset for Stage 1 EDA."""

from __future__ import annotations

import json
import random
from pathlib import Path

from datasets import load_dataset


def _percentile(sorted_vals: list[int], p: float) -> float:
    """Compute linear-interpolated percentile on a pre-sorted non-empty list."""
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def _is_unanswerable(qa: dict) -> bool:
    """Detect unanswerable questions from SQuAD-v2 style QA entries."""
    if qa.get("is_impossible") is not None:
        return bool(qa["is_impossible"])
    return len(qa.get("answers") or []) == 0


def flatten_split(split_ds) -> list[dict]:
    """Flatten nested article -> paragraphs -> qas rows into flat QA records."""
    records: list[dict] = []
    for article in split_ds:
        title = article.get("title", "")
        for para in article.get("paragraphs") or []:
            context = para.get("context", "")
            for qa in para.get("qas") or []:
                records.append(
                    {
                        "id": qa.get("id"),
                        "title": title,
                        "context": context,
                        "question": qa.get("question", ""),
                        "is_impossible": _is_unanswerable(qa),
                        "answers": qa.get("answers") or [],
                    }
                )
    return records


def summarize_split(split_ds) -> tuple[dict, list[dict]]:
    """Compute exact counts and length distributions for a nested PQuAD split."""
    records = flatten_split(split_ds)
    contexts = {r["context"] for r in records}
    unanswerable = sum(1 for r in records if r["is_impossible"])
    total = len(records)

    # Deduplicate contexts so length stats reflect unique passages, not QA repetitions.
    ctx_word_lens = sorted(len(c.split()) for c in contexts)
    q_word_lens = sorted(len(r["question"].split()) for r in records)

    summary = {
        "articles": len(split_ds),
        "unique_contexts": len(contexts),
        "total_questions": total,
        "answerable": total - unanswerable,
        "unanswerable": unanswerable,
        "unanswerable_pct": round((unanswerable / total) * 100, 2) if total else 0.0,
        "context_words": {
            "min": ctx_word_lens[0] if ctx_word_lens else 0,
            "p50": round(_percentile(ctx_word_lens, 0.50), 1),
            "p95": round(_percentile(ctx_word_lens, 0.95), 1),
            "max": ctx_word_lens[-1] if ctx_word_lens else 0,
        },
        "question_words": {
            "min": q_word_lens[0] if q_word_lens else 0,
            "p50": round(_percentile(q_word_lens, 0.50), 1),
            "p95": round(_percentile(q_word_lens, 0.95), 1),
            "max": q_word_lens[-1] if q_word_lens else 0,
        },
    }
    return summary, records


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    experiments_dir = root / "experiments"
    data_dir = root / "data"
    experiments_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Gholamreza/pquad parquet splits from Hugging Face...")
    data_files = {
        "train": "hf://datasets/Gholamreza/pquad/data/train-00000-of-00001-0aff5187055624ce.parquet",
        "validation": (
            "hf://datasets/Gholamreza/pquad/data/"
            "Validation-00000-of-00001-313a08a303212e2f.parquet"
        ),
        "test": "hf://datasets/Gholamreza/pquad/data/test-00000-of-00001-328561f394e389d6.parquet",
    }
    ds = load_dataset("parquet", data_files=data_files)

    print("\nSplits:", list(ds.keys()))
    print("Features:", ds["train"].features)

    splits_summary: dict[str, dict] = {}
    val_records: list[dict] = []
    for name in ds.keys():
        summary, records = summarize_split(ds[name])
        splits_summary[name] = summary
        if name == "validation":
            val_records = records

    report = {
        "dataset": "Gholamreza/pquad",
        "splits": splits_summary,
    }

    report_path = experiments_dir / "stage1_eda.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved EDA report to {report_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    # Export 100 validation QA samples for manual ambiguity inspection (never touch test).
    rng = random.Random(42)
    sampled = rng.sample(val_records, k=min(100, len(val_records)))
    samples_out = [
        {
            "id": r["id"],
            "title": r["title"],
            "question": r["question"],
            "is_impossible": r["is_impossible"],
            "answers": r["answers"],
            "context_preview": r["context"][:240],
        }
        for r in sampled
    ]

    sample_path = data_dir / "eda_sample_100.json"
    sample_path.write_text(json.dumps(samples_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(samples_out)} validation samples to {sample_path}")


if __name__ == "__main__":
    main()
