"""Shared PQuAD validation loader with local caching to avoid repeated HF Hub calls."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from datasets import Dataset, load_dataset

VALIDATION_PARQUET = (
    "hf://datasets/Gholamreza/pquad/data/"
    "Validation-00000-of-00001-313a08a303212e2f.parquet"
)


def context_id(context: str) -> str:
    """Return deterministic 12-char SHA-1 ID for a context paragraph."""
    return hashlib.sha1(context.encode("utf-8")).hexdigest()[:12]


def load_validation_corpus_and_queries(
    data_dir: Path,
) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    """Load unique validation contexts and answerable (question, gold_doc_id) pairs.

    Caches the extracted validation corpus and queries under data_dir so offline
    runs and repeated benchmarks never hit Hugging Face Hub.
    """
    cache_file = data_dir / "pquad_validation_answerable.json"
    if cache_file.exists():
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        doc_ids = [d["doc_id"] for d in payload["docs"]]
        texts = [d["text"] for d in payload["docs"]]
        eval_queries = [(q["question"], q["gold_id"]) for q in payload["queries"]]
        return doc_ids, texts, eval_queries

    # Prefer already-cached Arrow shard on disk before hitting Hugging Face Hub.
    hf_cache = Path.home() / ".cache" / "huggingface" / "datasets" / "parquet"
    arrow_matches = sorted(hf_cache.glob("**/parquet-validation.arrow"))
    if arrow_matches:
        ds = Dataset.from_file(str(arrow_matches[0]))
    else:
        ds = load_dataset("parquet", data_files={"validation": VALIDATION_PARQUET})["validation"]

    corpus_map: dict[str, str] = {}
    eval_queries: list[tuple[str, str]] = []
    for article in ds:
        for para in article.get("paragraphs") or []:
            context = para.get("context", "")
            doc_id = context_id(context)
            corpus_map.setdefault(doc_id, context)
            for qa in para.get("qas") or []:
                is_impossible = bool(qa.get("is_impossible")) or len(qa.get("answers") or []) == 0
                if not is_impossible:
                    eval_queries.append((qa.get("question", ""), doc_id))

    doc_ids = list(corpus_map.keys())
    texts = [corpus_map[d] for d in doc_ids]

    data_dir.mkdir(parents=True, exist_ok=True)
    cache_payload = {
        "docs": [{"doc_id": d, "text": t} for d, t in zip(doc_ids, texts, strict=True)],
        "queries": [{"question": q, "gold_id": g} for q, g in eval_queries],
    }
    cache_file.write_text(json.dumps(cache_payload, ensure_ascii=False), encoding="utf-8")
    return doc_ids, texts, eval_queries
