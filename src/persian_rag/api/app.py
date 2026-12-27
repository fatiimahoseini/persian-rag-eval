"""FastAPI application for retrieval (/search) and grounded RAG QA (/ask)."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from fastapi import FastAPI, HTTPException

from persian_rag.api.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from persian_rag.config import Settings, get_settings
from persian_rag.rag.bm25 import BM25Retriever
from persian_rag.rag.embedders import Embedder, OllamaEmbedder
from persian_rag.rag.generate import GeminiGenerator, Generator, OllamaGenerator
from persian_rag.rag.hybrid import HybridRetriever
from persian_rag.rag.reranker import GeminiListwiseReranker, Reranker
from persian_rag.rag.vector_store import VectorIndex


@dataclass
class RetrievalState:
    """Holds loaded retrieval indexes and optional reranker/generator providers."""

    doc_texts: dict[str, str]
    bm25: BM25Retriever | None = None
    vector_index: VectorIndex | None = None
    embedder: Embedder | None = None
    reranker: Reranker | None = None
    generator: Generator | None = None


def _select_reranker(settings: Settings) -> Reranker | None:
    if settings.gemini_api_key and not settings.gemini_api_key.startswith("your-"):
        return GeminiListwiseReranker(
            api_key=settings.gemini_api_key, model=settings.gemini_llm_model
        )
    return None


def _select_generator(settings: Settings) -> Generator:
    if settings.gemini_api_key and not settings.gemini_api_key.startswith("your-"):
        return GeminiGenerator(api_key=settings.gemini_api_key, model=settings.gemini_llm_model)
    return OllamaGenerator(model=settings.ollama_llm_model, base_url=settings.ollama_base_url)


def _load_default_state() -> RetrievalState:
    """Load cached dense index (if built), BM25 index, reranker, and LLM generator."""
    settings = get_settings()
    cache_dir = settings.data_dir / "cache" / "ollama_bge_m3"
    if not (cache_dir / "vectors.npy").exists():
        return RetrievalState(doc_texts={})

    vector_index = VectorIndex.load(cache_dir)
    doc_texts = dict(zip(vector_index.doc_ids, vector_index.texts, strict=True))
    bm25 = BM25Retriever(list(doc_texts.items()))
    embedder = OllamaEmbedder(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )
    return RetrievalState(
        doc_texts=doc_texts,
        bm25=bm25,
        vector_index=vector_index,
        embedder=embedder,
        reranker=_select_reranker(settings),
        generator=_select_generator(settings),
    )


def _run_retrieval(
    st: RetrievalState,
    query: str,
    top_k: int,
    mode: str,
    rerank: bool,
) -> tuple[list[tuple[str, float]], bool]:
    """Run bm25/dense/hybrid retrieval with optional API reranking."""
    candidate_k = max(top_k, 15) if rerank else top_k

    try:
        if mode == "bm25":
            if st.bm25 is None:
                raise HTTPException(status_code=503, detail="BM25 index is not loaded")
            raw_hits = st.bm25.retrieve(query, top_k=candidate_k)
        elif mode == "dense":
            if st.vector_index is None or st.embedder is None:
                raise HTTPException(status_code=503, detail="Dense index is not loaded")
            query_vec = st.embedder.embed_query(query)
            raw_hits = st.vector_index.search(query_vec, top_k=candidate_k)
        else:
            if st.bm25 is None or st.vector_index is None or st.embedder is None:
                raise HTTPException(status_code=503, detail="Hybrid index is not loaded")
            hybrid = HybridRetriever(st.bm25, st.vector_index, st.embedder, candidate_k=20)
            raw_hits = hybrid.retrieve(query, top_k=candidate_k)
    except httpx.HTTPError as exc:
        provider = st.embedder.name if st.embedder else "unknown"
        raise HTTPException(
            status_code=502, detail=f"Embedding backend error ({provider}): {exc}"
        ) from exc

    did_rerank = False
    if rerank:
        if st.reranker is None:
            raise HTTPException(status_code=503, detail="No reranker provider is configured")
        candidates = [(doc_id, st.doc_texts.get(doc_id, "")) for doc_id, _ in raw_hits]
        try:
            raw_hits = st.reranker.rerank(query, candidates, top_k=top_k)
            did_rerank = True
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502, detail=f"Reranker backend error ({st.reranker.name}): {exc}"
            ) from exc

    return raw_hits[:top_k], did_rerank


def create_app(state: RetrievalState | None = None) -> FastAPI:
    """Application factory so tests can inject an in-memory RetrievalState."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.retrieval = state if state is not None else _load_default_state()
        yield

    app = FastAPI(
        title="Persian RAG & Eval API",
        version="0.2.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        st: RetrievalState = app.state.retrieval
        return HealthResponse(
            status="ok",
            bm25_docs=len(st.bm25.doc_ids) if st.bm25 else 0,
            dense_docs=len(st.vector_index.doc_ids) if st.vector_index else 0,
            dense_provider=st.embedder.name if st.embedder else None,
            reranker_provider=st.reranker.name if st.reranker else None,
            generator_provider=st.generator.name if st.generator else None,
        )

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        st: RetrievalState = app.state.retrieval
        t0 = time.perf_counter()
        raw_hits, did_rerank = _run_retrieval(st, req.query, req.top_k, req.mode, req.rerank)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        hits = [
            SearchHit(doc_id=doc_id, score=round(score, 4), text=st.doc_texts.get(doc_id, ""))
            for doc_id, score in raw_hits
        ]
        return SearchResponse(
            query=req.query,
            mode=req.mode,
            reranked=did_rerank,
            latency_ms=latency_ms,
            hits=hits,
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        st: RetrievalState = app.state.retrieval
        if st.generator is None:
            raise HTTPException(status_code=503, detail="No generator provider is configured")

        t0 = time.perf_counter()
        raw_hits, did_rerank = _run_retrieval(st, req.query, req.top_k, req.mode, req.rerank)
        contexts = [(doc_id, st.doc_texts.get(doc_id, "")) for doc_id, _ in raw_hits]
        try:
            gen_res = st.generator.generate(req.query, contexts)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502, detail=f"Generator backend error ({st.generator.name}): {exc}"
            ) from exc

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        hits = [
            SearchHit(doc_id=doc_id, score=round(score, 4), text=st.doc_texts.get(doc_id, ""))
            for doc_id, score in raw_hits
        ]
        return AskResponse(
            query=req.query,
            answer=gen_res.answer,
            citations=gen_res.citations,
            abstained=gen_res.abstained,
            model=gen_res.model,
            mode=req.mode,
            reranked=did_rerank,
            latency_ms=latency_ms,
            hits=hits,
        )

    return app


app = create_app()
