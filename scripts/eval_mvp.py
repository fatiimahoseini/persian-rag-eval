"""Evaluate Stage 4 MVP: Hybrid+Reranker retrieval, QA EM/F1, and abstention on PQuAD."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from datasets import Dataset, load_dataset

from persian_rag.config import Settings, get_settings
from persian_rag.eval.metrics import mean_reciprocal_rank, recall_at_k
from persian_rag.eval.qa_metrics import exact_match, token_f1
from persian_rag.rag.bm25 import BM25Retriever
from persian_rag.rag.dataset import VALIDATION_PARQUET, context_id
from persian_rag.rag.generate import GeminiGenerator, Generator, OllamaGenerator
from persian_rag.rag.hybrid import reciprocal_rank_fusion
from persian_rag.rag.reranker import GeminiListwiseReranker, Reranker
from persian_rag.rag.vector_store import VectorIndex


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def _load_validation_with_answers(data_dir: Path) -> tuple[list[dict], list[dict]]:
    """Load validation answerable and unanswerable QA records with gold answers."""
    cache_file = data_dir / "pquad_validation_full_eval.json"
    if cache_file.exists():
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        return payload["answerable"], payload["unanswerable"]

    hf_cache = Path.home() / ".cache" / "huggingface" / "datasets" / "parquet"
    arrow_matches = sorted(hf_cache.glob("**/parquet-validation.arrow"))
    if arrow_matches:
        ds = Dataset.from_file(str(arrow_matches[0]))
    else:
        ds = load_dataset("parquet", data_files={"validation": VALIDATION_PARQUET})["validation"]

    answerable: list[dict] = []
    unanswerable: list[dict] = []
    for article in ds:
        for para in article.get("paragraphs") or []:
            context = para.get("context", "")
            gold_id = context_id(context)
            for qa in para.get("qas") or []:
                answers = [a.get("text", "") for a in (qa.get("answers") or []) if a.get("text")]
                is_imp = bool(qa.get("is_impossible")) or len(answers) == 0
                rec = {
                    "id": qa.get("id"),
                    "question": qa.get("question", ""),
                    "gold_id": gold_id,
                    "answers": answers,
                }
                if is_imp:
                    unanswerable.append(rec)
                else:
                    answerable.append(rec)

    data_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps({"answerable": answerable, "unanswerable": unanswerable}, ensure_ascii=False),
        encoding="utf-8",
    )
    return answerable, unanswerable


def _build_reranker(choice: str, settings: Settings) -> Reranker | None:
    if choice == "none":
        return None
    if choice in ("gemini", "auto") and settings.gemini_api_key:
        return GeminiListwiseReranker(settings.gemini_api_key, model=settings.gemini_llm_model)
    return None


def _build_generator(choice: str, settings: Settings) -> Generator:
    if choice == "ollama":
        return OllamaGenerator(model=settings.ollama_llm_model, base_url=settings.ollama_base_url)
    return GeminiGenerator(api_key=settings.gemini_api_key, model=settings.gemini_llm_model)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage 4 MVP (Reranker + QA + Abstain).")
    parser.add_argument(
        "--reranker",
        choices=["auto", "gemini", "none"],
        default="auto",
    )
    parser.add_argument("--generator", choices=["gemini", "ollama"], default="ollama")
    parser.add_argument("--num-answerable", type=int, default=40)
    parser.add_argument("--num-unanswerable", type=int, default=20)
    parser.add_argument("--candidate-k", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    settings = get_settings()
    root = Path(__file__).resolve().parents[1]
    cache_dir = settings.data_dir / "cache" / "ollama_bge_m3"
    experiments_dir = root / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)

    vector_index = VectorIndex.load(cache_dir)
    doc_texts = dict(zip(vector_index.doc_ids, vector_index.texts, strict=True))
    bm25 = BM25Retriever(list(doc_texts.items()))
    query_matrix = np.load(cache_dir / "query_vectors.npy")

    answerable, unanswerable = _load_validation_with_answers(settings.data_dir)
    # Map cached query vectors (ordered identically to answerable records in dataset.py).
    ans_with_vec = [(rec, query_matrix[i]) for i, rec in enumerate(answerable)]

    rng = random.Random(args.seed)
    ans_sample = rng.sample(ans_with_vec, k=min(args.num_answerable, len(ans_with_vec)))
    unans_sample = rng.sample(unanswerable, k=min(args.num_unanswerable, len(unanswerable)))

    reranker = _build_reranker(args.reranker, settings)
    generator = _build_generator(args.generator, settings)

    pre_r1, pre_r5, pre_mrr = [], [], []
    post_r1, post_r5, post_mrr = [], [], []
    em_scores, f1_scores = [], []
    rerank_latencies_ms: list[float] = []
    gen_latencies_ms: list[float] = []
    total_in_tokens = 0
    total_out_tokens = 0

    for rec, q_vec in ans_sample:
        q = rec["question"]
        gold_id = rec["gold_id"]
        bm25_hits = bm25.retrieve(q, top_k=20)
        dense_hits = vector_index.search(q_vec, top_k=20)
        hybrid_hits = reciprocal_rank_fusion(
            [bm25_hits, dense_hits], rrf_k=60, top_k=args.candidate_k
        )

        pre_ids = [d for d, _ in hybrid_hits[:5]]
        pre_r1.append(recall_at_k(pre_ids, gold_id, k=1))
        pre_r5.append(recall_at_k(pre_ids, gold_id, k=5))
        pre_mrr.append((pre_ids, gold_id))

        final_hits = hybrid_hits[:5]
        if reranker is not None:
            candidates = [(d, doc_texts[d]) for d, _ in hybrid_hits]
            t_r = time.perf_counter()
            final_hits = reranker.rerank(q, candidates, top_k=5)
            rerank_latencies_ms.append((time.perf_counter() - t_r) * 1000.0)

        post_ids = [d for d, _ in final_hits]
        post_r1.append(recall_at_k(post_ids, gold_id, k=1))
        post_r5.append(recall_at_k(post_ids, gold_id, k=5))
        post_mrr.append((post_ids, gold_id))

        contexts = [(d, doc_texts[d]) for d, _ in final_hits[:3]]
        t_g = time.perf_counter()
        gen_res = generator.generate(q, contexts)
        gen_latencies_ms.append((time.perf_counter() - t_g) * 1000.0)

        em_scores.append(exact_match(gen_res.answer, rec["answers"]))
        f1_scores.append(token_f1(gen_res.answer, rec["answers"]))
        total_in_tokens += gen_res.input_tokens or 0
        total_out_tokens += gen_res.output_tokens or 0

    # Abstention evaluation on unanswerable questions (top-3 hybrid contexts).
    abstained_correct = 0
    for rec in unans_sample:
        q = rec["question"]
        bm25_hits = bm25.retrieve(q, top_k=5)
        contexts = [(d, doc_texts[d]) for d, _ in bm25_hits[:3]]
        gen_res = generator.generate(q, contexts)
        if gen_res.abstained:
            abstained_correct += 1

    rerank_latencies_ms.sort()
    gen_latencies_ms.sort()
    n_ans = len(ans_sample)
    n_unans = len(unans_sample)

    report = {
        "stage": "stage4_mvp_eval",
        "seed": args.seed,
        "num_answerable": n_ans,
        "num_unanswerable": n_unans,
        "reranker": reranker.name if reranker else "none",
        "generator": generator.name,
        "retrieval_before_rerank": {
            "recall_at_1": round(sum(pre_r1) / n_ans, 4),
            "recall_at_5": round(sum(pre_r5) / n_ans, 4),
            "mrr": round(mean_reciprocal_rank(pre_mrr), 4),
        },
        "retrieval_after_rerank": {
            "recall_at_1": round(sum(post_r1) / n_ans, 4),
            "recall_at_5": round(sum(post_r5) / n_ans, 4),
            "mrr": round(mean_reciprocal_rank(post_mrr), 4),
            "rerank_p50_ms": round(_percentile(rerank_latencies_ms, 0.50), 1),
            "rerank_p95_ms": round(_percentile(rerank_latencies_ms, 0.95), 1),
        },
        "generation": {
            "exact_match": round(sum(em_scores) / n_ans, 4),
            "token_f1": round(sum(f1_scores) / n_ans, 4),
            "abstention_accuracy": round(abstained_correct / n_unans, 4) if n_unans else 0.0,
            "gen_p50_ms": round(_percentile(gen_latencies_ms, 0.50), 1),
            "gen_p95_ms": round(_percentile(gen_latencies_ms, 0.95), 1),
            "total_input_tokens": total_in_tokens,
            "total_output_tokens": total_out_tokens,
        },
    }

    out_path = experiments_dir / "stage4_mvp.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
