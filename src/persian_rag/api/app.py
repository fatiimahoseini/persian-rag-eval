"""FastAPI application for Stage 3 retrieval (/health and /search)."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from fastapi import FastAPI, HTTPException

from persian_rag.api.schemas import HealthResponse, SearchHit, SearchRequest, SearchResponse
from persian_rag.config import get_settings
from persian_rag.rag.bm25 import BM25Retriever
from persian_rag.rag.embedders import Embedder, OllamaEmbedder
from persian_rag.rag.vector_store import VectorIndex


@dataclass
class RetrievalState:
    """Holds loaded retrieval indexes and optional dense embedder."""

    doc_texts: dict[str, str]
    bm25: BM25Retriever | None = None
    vector_index: VectorIndex | None = None
    embedder: Embedder | None = None


def _load_default_state() -> RetrievalState:
    """Load cached dense index (if built) and matching BM25 index from disk."""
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
    )


def create_app(state: RetrievalState | None = None) -> FastAPI:
    """Application factory so tests can inject an in-memory RetrievalState."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.retrieval = state if state is not None else _load_default_state()
        yield

    app = FastAPI(
        title="Persian RAG & Eval API",
        version="0.1.0",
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
        )

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        st: RetrievalState = app.state.retrieval
        t0 = time.perf_counter()

        if req.mode == "bm25":
            if st.bm25 is None:
                raise HTTPException(status_code=503, detail="BM25 index is not loaded")
            raw_hits = st.bm25.retrieve(req.query, top_k=req.top_k)
        else:
            if st.vector_index is None or st.embedder is None:
                raise HTTPException(status_code=503, detail="Dense index is not loaded")
            try:
                query_vec = st.embedder.embed_query(req.query)
            except httpx.HTTPError as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"Embedding backend error ({st.embedder.name}): {exc}",
                ) from exc
            raw_hits = st.vector_index.search(query_vec, top_k=req.top_k)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        hits = [
            SearchHit(doc_id=doc_id, score=round(score, 4), text=st.doc_texts.get(doc_id, ""))
            for doc_id, score in raw_hits
        ]
        return SearchResponse(query=req.query, mode=req.mode, latency_ms=latency_ms, hits=hits)

    return app


app = create_app()
