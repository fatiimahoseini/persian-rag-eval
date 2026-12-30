"""FastAPI application for retrieval (/search), grounded QA (/ask), and SSE (/ask/stream)."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from urllib.parse import urlparse

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from persian_rag.api.cache import TTLCache
from persian_rag.api.logging_utils import configure_json_logging, request_id_ctx
from persian_rag.api.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    OllamaModelItem,
    OllamaModelsResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from persian_rag.config import Settings, get_settings
from persian_rag.eval.qa_metrics import is_abstention
from persian_rag.rag.bm25 import BM25Retriever
from persian_rag.rag.embedders import Embedder, OllamaEmbedder
from persian_rag.rag.generate import (
    GeminiGenerator,
    Generator,
    OllamaGenerator,
    OpenAIGenerator,
    list_ollama_models,
)
from persian_rag.rag.hybrid import HybridRetriever
from persian_rag.rag.normalize import normalize_text
from persian_rag.rag.reranker import CrossEncoderReranker, GeminiListwiseReranker, Reranker
from persian_rag.rag.vector_store import VectorIndex

logger = configure_json_logging()


@dataclass
class RetrievalState:
    """Holds loaded retrieval indexes, optional providers, and bounded TTL caches."""

    doc_texts: dict[str, str]
    bm25: BM25Retriever | None = None
    vector_index: VectorIndex | None = None
    embedder: Embedder | None = None
    reranker: Reranker | None = None
    generator: Generator | None = None
    embed_cache: TTLCache[np.ndarray] = field(
        default_factory=lambda: TTLCache(max_size=512, ttl_seconds=600.0)
    )
    ask_cache: TTLCache[AskResponse] = field(
        default_factory=lambda: TTLCache(max_size=256, ttl_seconds=300.0)
    )
    settings: Settings = field(default_factory=get_settings)
    ollama_http_client: httpx.Client | None = None


def _is_configured_key(key: str) -> bool:
    return bool(key and not key.startswith("your-"))


def _validate_http_url(url: str) -> str:
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise HTTPException(
            status_code=400, detail="base_url must be a valid http:// or https:// URL"
        )
    return cleaned.rstrip("/")


def _sanitize_error(message: str, secret: str) -> str:
    """Redact transient API keys if an upstream HTTP library echoes them in an error."""
    if secret and secret in message:
        return message.replace(secret, "[REDACTED]")
    return message


def _close_if_ephemeral(generator: Generator, is_ephemeral: bool) -> None:
    if is_ephemeral and hasattr(generator, "close"):
        generator.close()


def _select_reranker(settings: Settings) -> Reranker | None:
    choice = settings.reranker_type.lower()
    if choice == "none":
        return None
    if choice == "cross_encoder":
        return CrossEncoderReranker(
            model_name=settings.reranker_model,
            adapter_path=settings.reranker_adapter_path or None,
        )
    if choice == "auto" and settings.reranker_adapter_path:
        return CrossEncoderReranker(
            model_name=settings.reranker_model,
            adapter_path=settings.reranker_adapter_path,
        )
    if settings.gemini_api_key and not settings.gemini_api_key.startswith("your-"):
        return GeminiListwiseReranker(
            api_key=settings.gemini_api_key, model=settings.gemini_llm_model
        )
    return None


def _select_generator(settings: Settings) -> Generator:
    if _is_configured_key(settings.gemini_api_key):
        return GeminiGenerator(api_key=settings.gemini_api_key, model=settings.gemini_llm_model)
    if _is_configured_key(settings.openai_api_key):
        return OpenAIGenerator(
            api_key=settings.openai_api_key,
            model=settings.openai_llm_model,
            base_url=settings.openai_base_url,
        )
    return OllamaGenerator(model=settings.ollama_llm_model, base_url=settings.ollama_base_url)


def _resolve_generator(st: RetrievalState, req: AskRequest) -> tuple[Generator, bool, str]:
    """Select either the default generator or an ephemeral per-request provider."""
    has_override = any(
        val is not None for val in (req.provider, req.model, req.api_key, req.base_url)
    )
    if not has_override:
        if st.generator is None:
            raise HTTPException(status_code=503, detail="No generator provider is configured")
        return st.generator, False, ""

    provider = req.provider
    if provider is None:
        prefix = st.generator.name.split("/", 1)[0] if st.generator else ""
        if prefix not in {"ollama", "gemini", "openai"}:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Specify 'provider' (ollama, gemini, or openai) when overriding LLM settings"
                ),
            )
        provider = prefix  # type: ignore[assignment]

    req_key = req.api_key.get_secret_value().strip() if req.api_key is not None else ""
    validated_base_url = _validate_http_url(req.base_url) if req.base_url is not None else None

    if provider == "ollama":
        model = req.model or st.settings.ollama_llm_model
        base_url = validated_base_url or st.settings.ollama_base_url
        return OllamaGenerator(model=model, base_url=base_url), True, ""

    if provider == "gemini":
        env_key = (
            st.settings.gemini_api_key if _is_configured_key(st.settings.gemini_api_key) else ""
        )
        api_key = req_key or env_key
        if not api_key:
            raise HTTPException(
                status_code=400,
                detail="Gemini API key is required (pass api_key or configure GEMINI_API_KEY)",
            )
        model = req.model or st.settings.gemini_llm_model
        return GeminiGenerator(api_key=api_key, model=model), True, api_key

    env_key = st.settings.openai_api_key if _is_configured_key(st.settings.openai_api_key) else ""
    api_key = req_key or env_key
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="OpenAI API key is required (pass api_key or configure OPENAI_API_KEY)",
        )
    model = req.model or st.settings.openai_llm_model
    base_url = validated_base_url or st.settings.openai_base_url
    return OpenAIGenerator(api_key=api_key, model=model, base_url=base_url), True, api_key


def _load_default_state() -> RetrievalState:
    """Load cached dense index (if built), BM25 index, reranker, and LLM generator."""
    settings = get_settings()
    cache_dir = settings.data_dir / "cache" / "ollama_bge_m3"
    if not (cache_dir / "vectors.npy").exists():
        return RetrievalState(doc_texts={}, settings=settings)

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
        settings=settings,
    )


def _embed_query_cached(st: RetrievalState, query: str) -> tuple[np.ndarray, bool]:
    """Return L2-normalized query vector from cache when available."""
    assert st.embedder is not None
    key = f"{st.embedder.name}:{normalize_text(query)}"
    cached_vec = st.embed_cache.get(key)
    if cached_vec is not None:
        return cached_vec, True
    vec = st.embedder.embed_query(query)
    st.embed_cache.set(key, vec)
    return vec, False


def _run_retrieval(
    st: RetrievalState,
    query: str,
    top_k: int,
    mode: str,
    rerank: bool,
) -> tuple[list[tuple[str, float]], bool, bool]:
    """Run bm25/dense/hybrid retrieval with optional API reranking and embed caching."""
    candidate_k = max(top_k, 15) if rerank else top_k
    embed_cached = False

    try:
        if mode == "bm25":
            if st.bm25 is None:
                raise HTTPException(status_code=503, detail="BM25 index is not loaded")
            raw_hits = st.bm25.retrieve(query, top_k=candidate_k)
        elif mode == "dense":
            if st.vector_index is None or st.embedder is None:
                raise HTTPException(status_code=503, detail="Dense index is not loaded")
            query_vec, embed_cached = _embed_query_cached(st, query)
            raw_hits = st.vector_index.search(query_vec, top_k=candidate_k)
        else:
            if st.bm25 is None or st.vector_index is None or st.embedder is None:
                raise HTTPException(status_code=503, detail="Hybrid index is not loaded")
            query_vec, embed_cached = _embed_query_cached(st, query)
            hybrid = HybridRetriever(st.bm25, st.vector_index, st.embedder, candidate_k=20)
            raw_hits = hybrid.retrieve(query, top_k=candidate_k, query_vec=query_vec)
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

    return raw_hits[:top_k], did_rerank, embed_cached


def _sse_event(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(state: RetrievalState | None = None) -> FastAPI:
    """Application factory so tests can inject an in-memory RetrievalState."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.retrieval = state if state is not None else _load_default_state()
        yield

    app = FastAPI(
        title="Persian RAG & Eval API",
        version="0.3.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = request_id_ctx.set(req_id)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.exception(
                "unhandled_error",
                extra={
                    "extra_fields": {
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": 500,
                        "latency_ms": latency_ms,
                    }
                },
            )
            request_id_ctx.reset(token)
            return JSONResponse(
                status_code=500,
                content={"detail": "Internal server error", "request_id": req_id},
                headers={"X-Request-ID": req_id},
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "http_request",
            extra={
                "extra_fields": {
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": latency_ms,
                }
            },
        )
        request_id_ctx.reset(token)
        return response

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        st: RetrievalState = app.state.retrieval
        total_reqs = st.ask_cache.hits + st.ask_cache.misses
        hit_rate = round(st.ask_cache.hits / total_reqs, 4) if total_reqs else 0.0
        return HealthResponse(
            status="ok",
            bm25_docs=len(st.bm25.doc_ids) if st.bm25 else 0,
            dense_docs=len(st.vector_index.doc_ids) if st.vector_index else 0,
            dense_provider=st.embedder.name if st.embedder else None,
            reranker_provider=st.reranker.name if st.reranker else None,
            generator_provider=st.generator.name if st.generator else None,
            cache_entries=len(st.ask_cache) + len(st.embed_cache),
            cache_hit_rate=hit_rate,
        )

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        st: RetrievalState = app.state.retrieval
        t0 = time.perf_counter()
        raw_hits, did_rerank, embed_cached = _run_retrieval(
            st, req.query, req.top_k, req.mode, req.rerank
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        hits = [
            SearchHit(doc_id=doc_id, score=round(score, 4), text=st.doc_texts.get(doc_id, ""))
            for doc_id, score in raw_hits
        ]
        return SearchResponse(
            query=req.query,
            mode=req.mode,
            reranked=did_rerank,
            cached=embed_cached,
            latency_ms=latency_ms,
            hits=hits,
        )

    @app.get("/providers/ollama/models", response_model=OllamaModelsResponse)
    def ollama_models(base_url: str | None = None) -> OllamaModelsResponse:
        st: RetrievalState = app.state.retrieval
        target_url = (
            _validate_http_url(base_url)
            if base_url is not None
            else st.settings.ollama_base_url.rstrip("/")
        )
        try:
            models = list_ollama_models(target_url, client=st.ollama_http_client)
        except (httpx.HTTPError, ValueError) as exc:
            return OllamaModelsResponse(
                base_url=target_url,
                available=False,
                models=[],
                error=f"Ollama unavailable: {exc}",
            )
        return OllamaModelsResponse(
            base_url=target_url,
            available=True,
            models=[
                OllamaModelItem(
                    name=m.name,
                    size_bytes=m.size_bytes,
                    parameter_size=m.parameter_size,
                    family=m.family,
                )
                for m in models
            ],
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        st: RetrievalState = app.state.retrieval
        generator, is_ephemeral, secret = _resolve_generator(st, req)
        # Never cache requests that carry a caller-supplied API key.
        bypass_cache = req.api_key is not None
        cache_key = (
            f"{normalize_text(req.query)}|{req.top_k}|{req.mode}|{req.rerank}"
            f"|{generator.name}|{req.base_url or ''}"
        )

        try:
            if not bypass_cache:
                cached_resp = st.ask_cache.get(cache_key)
                if cached_resp is not None:
                    return cached_resp.model_copy(update={"cached": True, "latency_ms": 0.0})

            t0 = time.perf_counter()
            raw_hits, did_rerank, _ = _run_retrieval(
                st, req.query, req.top_k, req.mode, req.rerank
            )
            contexts = [(doc_id, st.doc_texts.get(doc_id, "")) for doc_id, _ in raw_hits]
            try:
                gen_res = generator.generate(req.query, contexts)
            except (httpx.HTTPError, RuntimeError) as exc:
                safe_err = _sanitize_error(str(exc), secret)
                raise HTTPException(
                    status_code=502,
                    detail=f"Generator backend error ({generator.name}): {safe_err}",
                ) from exc

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            hits = [
                SearchHit(doc_id=doc_id, score=round(score, 4), text=st.doc_texts.get(doc_id, ""))
                for doc_id, score in raw_hits
            ]
            response = AskResponse(
                query=req.query,
                answer=gen_res.answer,
                citations=gen_res.citations,
                abstained=gen_res.abstained,
                model=gen_res.model,
                mode=req.mode,
                reranked=did_rerank,
                cached=False,
                latency_ms=latency_ms,
                hits=hits,
            )
            if not bypass_cache:
                st.ask_cache.set(cache_key, response)
            return response
        finally:
            _close_if_ephemeral(generator, is_ephemeral)

    @app.post("/ask/stream")
    def ask_stream(req: AskRequest) -> StreamingResponse:
        st: RetrievalState = app.state.retrieval
        generator, is_ephemeral, secret = _resolve_generator(st, req)

        t0 = time.perf_counter()
        try:
            raw_hits, did_rerank, _ = _run_retrieval(
                st, req.query, req.top_k, req.mode, req.rerank
            )
        except Exception:
            _close_if_ephemeral(generator, is_ephemeral)
            raise

        contexts = [(doc_id, st.doc_texts.get(doc_id, "")) for doc_id, _ in raw_hits]
        hits_payload = [
            {"doc_id": doc_id, "score": round(score, 4), "text": st.doc_texts.get(doc_id, "")}
            for doc_id, score in raw_hits
        ]

        def event_stream() -> Iterator[str]:
            yield _sse_event(
                "retrieval",
                {"mode": req.mode, "reranked": did_rerank, "hits": hits_payload},
            )
            chunks: list[str] = []
            try:
                for token in generator.generate_stream(req.query, contexts):
                    chunks.append(token)
                    yield _sse_event("token", {"text": token})
            except (httpx.HTTPError, RuntimeError) as exc:
                yield _sse_event("error", {"detail": _sanitize_error(str(exc), secret)})
                return
            finally:
                _close_if_ephemeral(generator, is_ephemeral)

            full_answer = "".join(chunks).strip() or "نمی‌دانم"
            abstained = is_abstention(full_answer)
            citations = [] if abstained else [doc_id for doc_id, _ in raw_hits[:3]]
            yield _sse_event(
                "done",
                {
                    "answer": full_answer,
                    "citations": citations,
                    "abstained": abstained,
                    "model": generator.name,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            )

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


app = create_app()
