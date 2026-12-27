"""Run Stage 7 final holdout evaluation on the untouched PQuAD test split."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from datasets import Dataset, load_dataset

from persian_rag.config import get_settings
from persian_rag.eval.metrics import mean_reciprocal_rank, recall_at_k
from persian_rag.eval.qa_metrics import exact_match, token_f1
from persian_rag.rag.bm25 import BM25Retriever
from persian_rag.rag.dataset import context_id
from persian_rag.rag.embedders import OllamaEmbedder
from persian_rag.rag.generate import GeminiGenerator
from persian_rag.rag.hybrid import reciprocal_rank_fusion
from persian_rag.rag.vector_store import VectorIndex

TEST_PARQUET = (
    "hf://datasets/Gholamreza/pquad/data/test-00000-of-00001-328561f394e389d6.parquet"
)


def _load_test_split(data_dir: Path) -> tuple[list[str], list[str], list[dict], list[dict]]:
    cache_file = data_dir / "pquad_test_eval.json"
    if cache_file.exists():
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        doc_ids = [d["doc_id"] for d in payload["docs"]]
        texts = [d["text"] for d in payload["docs"]]
        return doc_ids, texts, payload["answerable"], payload["unanswerable"]

    hf_cache = Path.home() / ".cache" / "huggingface" / "datasets" / "parquet"
    arrow_matches = sorted(hf_cache.glob("**/parquet-test.arrow"))
    if arrow_matches:
        ds = Dataset.from_file(str(arrow_matches[0]))
    else:
        ds = load_dataset("parquet", data_files={"test": TEST_PARQUET})["test"]

    corpus_map: dict[str, str] = {}
    answerable: list[dict] = []
    unanswerable: list[dict] = []
    for article in ds:
        for para in article.get("paragraphs") or []:
            ctx = para.get("context", "")
            doc_id = context_id(ctx)
            corpus_map.setdefault(doc_id, ctx)
            for qa in para.get("qas") or []:
                answers = [a.get("text", "") for a in (qa.get("answers") or []) if a.get("text")]
                is_imp = bool(qa.get("is_impossible")) or len(answers) == 0
                rec = {"question": qa.get("question", ""), "gold_id": doc_id, "answers": answers}
                if is_imp:
                    unanswerable.append(rec)
                else:
                    answerable.append(rec)

    doc_ids = list(corpus_map.keys())
    texts = [corpus_map[d] for d in doc_ids]
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(
            {
                "docs": [{"doc_id": d, "text": t} for d, t in zip(doc_ids, texts, strict=True)],
                "answerable": answerable,
                "unanswerable": unanswerable,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return doc_ids, texts, answerable, unanswerable


def _embed_resumable(texts: list[str], embed_fn, partial_path: Path, chunk_size: int = 250):
    done_chunks: list[np.ndarray] = []
    start_idx = 0
    if partial_path.exists():
        existing = np.load(partial_path)
        start_idx = int(existing.shape[0])
        if start_idx > 0:
            done_chunks.append(existing)
    partial_path.parent.mkdir(parents=True, exist_ok=True)
    for idx in range(start_idx, len(texts), chunk_size):
        vecs = embed_fn(texts[idx : idx + chunk_size])
        done_chunks.append(vecs)
        np.save(partial_path, np.vstack(done_chunks))
        print(f"  Embedded {min(idx + chunk_size, len(texts))}/{len(texts)}")
    result = np.vstack(done_chunks)
    partial_path.unlink(missing_ok=True)
    return result


def _score_rankings(rankings: list[tuple[list[str], str]]) -> dict:
    n = len(rankings)
    return {
        "recall_at_1": round(sum(recall_at_k(r, g, 1) for r, g in rankings) / n, 4),
        "recall_at_5": round(sum(recall_at_k(r, g, 5) for r, g in rankings) / n, 4),
        "mrr": round(mean_reciprocal_rank(rankings), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Final holdout evaluation on PQuAD test split.")
    parser.add_argument("--qa-answerable", type=int, default=20)
    parser.add_argument("--qa-unanswerable", type=int, default=15)
    parser.add_argument("--skip-qa", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    settings = get_settings()
    root = Path(__file__).resolve().parents[1]
    cache_dir = settings.data_dir / "cache" / "test_ollama_bge_m3"
    experiments_dir = root / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)

    doc_ids, texts, answerable, unanswerable = _load_test_split(settings.data_dir)
    doc_texts = dict(zip(doc_ids, texts, strict=True))
    bm25 = BM25Retriever(list(doc_texts.items()))

    embedder = OllamaEmbedder(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )
    if (cache_dir / "vectors.npy").exists():
        vector_index = VectorIndex.load(cache_dir)
    else:
        print(f"[test] Embedding {len(texts)} unique test contexts with {embedder.name}...")
        doc_matrix = _embed_resumable(
            texts, embedder.embed_documents, cache_dir / "vectors.partial.npy"
        )
        vector_index = VectorIndex(doc_ids=doc_ids, texts=texts, matrix=doc_matrix)
        vector_index.save(cache_dir)

    questions = [r["question"] for r in answerable]
    q_vecs_path = cache_dir / "query_vectors.npy"
    if q_vecs_path.exists():
        query_matrix = np.load(q_vecs_path)
    else:
        print(f"[test] Embedding {len(questions)} test queries with {embedder.name}...")
        query_matrix = _embed_resumable(
            questions, embedder.embed_queries, cache_dir / "query_vectors.partial.npy"
        )
        np.save(q_vecs_path, query_matrix)

    bm25_rankings, dense_rankings, hybrid_rankings = [], [], []
    t0 = time.perf_counter()
    for i, rec in enumerate(answerable):
        q, gold = rec["question"], rec["gold_id"]
        b_hits = bm25.retrieve(q, top_k=20)
        d_hits = vector_index.search(query_matrix[i], top_k=20)
        h_hits = reciprocal_rank_fusion([b_hits, d_hits], rrf_k=60, top_k=5)
        bm25_rankings.append(([d for d, _ in b_hits[:5]], gold))
        dense_rankings.append(([d for d, _ in d_hits[:5]], gold))
        hybrid_rankings.append(([d for d, _ in h_hits], gold))
    retrieval_s = round(time.perf_counter() - t0, 2)

    report: dict = {
        "stage": "stage7_test_holdout",
        "dataset": "Gholamreza/pquad",
        "split": "test",
        "corpus_size": len(doc_ids),
        "num_answerable": len(answerable),
        "num_unanswerable": len(unanswerable),
        "retrieval_eval_time_s": retrieval_s,
        "retrieval": {
            "bm25": _score_rankings(bm25_rankings),
            "dense_bge_m3": _score_rankings(dense_rankings),
            "hybrid_rrf": _score_rankings(hybrid_rankings),
        },
    }

    if not args.skip_qa and settings.gemini_api_key:
        gen = GeminiGenerator(api_key=settings.gemini_api_key, model=settings.gemini_llm_model)
        rng = random.Random(args.seed)
        ans_with_idx = list(enumerate(answerable))
        ans_sample = rng.sample(ans_with_idx, k=min(args.qa_answerable, len(ans_with_idx)))
        unans_sample = rng.sample(unanswerable, k=min(args.qa_unanswerable, len(unanswerable)))

        em_scores, f1_scores = [], []
        for idx, rec in ans_sample:
            top_ids = hybrid_rankings[idx][0][:3]
            contexts = [(d, doc_texts[d]) for d in top_ids]
            res = gen.generate(rec["question"], contexts)
            em_scores.append(exact_match(res.answer, rec["answers"]))
            f1_scores.append(token_f1(res.answer, rec["answers"]))

        abstain_ok = 0
        for rec in unans_sample:
            top_hits = bm25.retrieve(rec["question"], top_k=3)
            contexts = [(d, doc_texts[d]) for d, _ in top_hits]
            if gen.generate(rec["question"], contexts).abstained:
                abstain_ok += 1

        report["generation_slice"] = {
            "seed": args.seed,
            "model": gen.name,
            "num_answerable": len(ans_sample),
            "num_unanswerable": len(unans_sample),
            "exact_match": round(sum(em_scores) / len(ans_sample), 4),
            "token_f1": round(sum(f1_scores) / len(ans_sample), 4),
            "abstention_accuracy": round(abstain_ok / len(unans_sample), 4),
        }

    out_path = experiments_dir / "stage7_test_holdout.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
