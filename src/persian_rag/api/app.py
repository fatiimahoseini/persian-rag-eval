"""FastAPI application for retrieval (/search), grounded QA (/ask), and SSE (/ask/stream)."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import httpx
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from persian_rag.api.cache import TTLCache
from persian_rag.api.logging_utils import configure_json_logging, request_id_ctx
from persian_rag.api.schemas import (
    AskRequest,
    AskResponse,
    CollectionItem,
    CollectionsResponse,
    DeleteCollectionResponse,
    HealthResponse,
    IngestFileResult,
    IngestResponse,
    OllamaModelItem,
    OllamaModelsResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from persian_rag.config import Settings, get_settings
from persian_rag.eval.qa_metrics import is_abstention
from persian_rag.rag.bm25 import BM25Retriever
from persian_rag.rag.collections import (
    DEFAULT_COLLECTION,
    CollectionData,
    CollectionStore,
    validate_collection_name,
)
from persian_rag.rag.embedders import Embedder, OllamaEmbedder
from persian_rag.rag.generate import (
    GeminiGenerator,
    Generator,
    OllamaGenerator,
    OpenAIGenerator,
    list_ollama_models,
)
from persian_rag.rag.hybrid import HybridRetriever
from persian_rag.rag.ingest import ingest_bytes
from persian_rag.rag.normalize import normalize_text
from persian_rag.rag.ocr import GeminiOCR, OCRProvider, OllamaOCR
from persian_rag.rag.qdrant_store import QdrantVectorStore
from persian_rag.rag.reranker import CrossEncoderReranker, GeminiListwiseReranker, Reranker
from persian_rag.rag.vector_store import VectorIndex

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
STATIC_DIR = Path(__file__).resolve().parent / "static"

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
    collections: CollectionStore | None = None
    ocr_provider: OCRProvider | None = None


class _TrackingOCRProvider:
    """Wrap an OCRProvider to detect whether OCR actually ran on a file."""

    def __init__(self, inner: OCRProvider) -> None:
        self._inner = inner
        self.name = inner.name
        self.used = False

    def extract_page_text(self, image_bytes: bytes, mime_type: str = "image/png") -> str:
        self.used = True
        return self._inner.extract_page_text(image_bytes, mime_type=mime_type)

    def extract_pages_text(self, images: list[bytes], mime_type: str = "image/png") -> str:
        self.used = True
        if hasattr(self._inner, "extract_pages_text"):
            return str(self._inner.extract_pages_text(images, mime_type=mime_type))
        parts = [self._inner.extract_page_text(img, mime_type=mime_type) for img in images]
        return "\n\n".join(p for p in parts if p.strip())


def _resolve_ocr_provider(
    st: RetrievalState,
    provider: Literal["auto", "gemini", "ollama"],
    model: str | None,
    api_key: str | None,
    base_url: str | None,
) -> tuple[OCRProvider, bool, str]:
    """Select an injected or ephemeral Vision-LLM OCR provider for scanned PDFs."""
    has_override = any(val for val in (model, api_key, base_url)) or provider != "auto"
    if st.ocr_provider is not None and not has_override:
        return st.ocr_provider, False, ""

    req_key = (api_key or "").strip()
    validated_base_url = _validate_http_url(base_url) if base_url else None
    env_gemini_key = (
        st.settings.gemini_api_key if _is_configured_key(st.settings.gemini_api_key) else ""
    )

    chosen = provider
    if chosen == "auto":
        chosen = "gemini" if (req_key or env_gemini_key) else "ollama"

    if chosen == "gemini":
        resolved_key = req_key or env_gemini_key
        if not resolved_key:
            raise HTTPException(
                status_code=400,
                detail="Gemini API key is required for Gemini OCR "
                "(set GEMINI_API_KEY or pass it in the Gemini panel)",
            )
        return (
            GeminiOCR(api_key=resolved_key, model=model or st.settings.gemini_llm_model),
            True,
            resolved_key,
        )

    return (
        OllamaOCR(
            model=model or st.settings.ollama_llm_model,
            base_url=validated_base_url or st.settings.ollama_base_url,
        ),
        True,
        "",
    )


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
    """Load collections (demo + user), optional Qdrant store, embedder, reranker, and LLM."""
    settings = get_settings()
    qdrant: QdrantVectorStore | None = None
    if settings.vector_store.lower() == "qdrant":
        qdrant = QdrantVectorStore(
            base_url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
        )

    demo_cache_dir = settings.data_dir / "cache" / "ollama_bge_m3"
    collections = CollectionStore(
        base_dir=settings.data_dir / "collections",
        demo_cache_dir=demo_cache_dir,
        demo_embed_model=f"ollama/{settings.ollama_embed_model}",
        qdrant=qdrant,
    )
    embedder = OllamaEmbedder(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )

    demo = (
        collections.get(DEFAULT_COLLECTION)
        if collections.has_collection(DEFAULT_COLLECTION)
        else None
    )
    return RetrievalState(
        doc_texts=demo.doc_texts if demo else {},
        bm25=demo.bm25 if demo else None,
        vector_index=demo.vector_index if demo else None,
        embedder=embedder,
        reranker=_select_reranker(settings),
        generator=_select_generator(settings),
        settings=settings,
        collections=collections,
    )


def _get_collection(st: RetrievalState, collection_name: str) -> CollectionData:
    """Resolve a collection by name, falling back to legacy fields for pquad-demo."""
    if st.collections is not None:
        try:
            return st.collections.get(collection_name)
        except KeyError as exc:
            raise HTTPException(
                status_code=404, detail=f"Collection '{collection_name}' not found"
            ) from exc

    if collection_name != DEFAULT_COLLECTION:
        raise HTTPException(status_code=404, detail=f"Collection '{collection_name}' not found")
    return CollectionData(
        name=DEFAULT_COLLECTION,
        doc_texts=st.doc_texts,
        doc_metadata={},
        bm25=st.bm25,
        vector_index=st.vector_index,
        embed_model=st.embedder.name if st.embedder else None,
        is_demo=True,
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
    col: CollectionData,
    query: str,
    top_k: int,
    mode: str,
    rerank: bool,
) -> tuple[list[tuple[str, float]], bool, bool]:
    """Run bm25/dense/hybrid retrieval on a collection with optional reranking."""
    candidate_k = max(top_k, 15) if rerank else top_k
    embed_cached = False
    dense_index = col.get_dense_index()

    try:
        if mode == "bm25":
            if col.bm25 is None:
                raise HTTPException(status_code=503, detail="BM25 index is not loaded")
            raw_hits = col.bm25.retrieve(query, top_k=candidate_k)
        elif mode == "dense":
            if dense_index is None or st.embedder is None:
                raise HTTPException(status_code=503, detail="Dense index is not loaded")
            query_vec, embed_cached = _embed_query_cached(st, query)
            raw_hits = dense_index.search(query_vec, top_k=candidate_k)
        else:
            if col.bm25 is None or dense_index is None or st.embedder is None:
                raise HTTPException(status_code=503, detail="Hybrid index is not loaded")
            query_vec, embed_cached = _embed_query_cached(st, query)
            hybrid = HybridRetriever(col.bm25, dense_index, st.embedder, candidate_k=20)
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
        candidates = [(doc_id, col.doc_texts.get(doc_id, "")) for doc_id, _ in raw_hits]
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
        version="2.0.0",
        lifespan=lifespan,
    )

    @app.get("/", include_in_schema=False)
    def web_ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")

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
        col_count = (
            len(st.collections.list_collections())
            if st.collections is not None
            else (1 if st.doc_texts else 0)
        )
        return HealthResponse(
            status="ok",
            bm25_docs=len(st.bm25.doc_ids) if st.bm25 else 0,
            dense_docs=len(st.vector_index.doc_ids) if st.vector_index else 0,
            dense_provider=st.embedder.name if st.embedder else None,
            reranker_provider=st.reranker.name if st.reranker else None,
            generator_provider=st.generator.name if st.generator else None,
            cache_entries=len(st.ask_cache) + len(st.embed_cache),
            cache_hit_rate=hit_rate,
            vector_store=st.settings.vector_store.lower(),
            collections_count=col_count,
        )

    @app.get("/collections", response_model=CollectionsResponse)
    def list_collections() -> CollectionsResponse:
        st: RetrievalState = app.state.retrieval
        if st.collections is not None:
            infos = st.collections.list_collections()
            items = [
                CollectionItem(
                    name=info.name,
                    doc_count=info.doc_count,
                    sources=info.sources,
                    embed_model=info.embed_model,
                    is_demo=info.is_demo,
                )
                for info in infos
            ]
        elif st.doc_texts:
            items = [
                CollectionItem(
                    name=DEFAULT_COLLECTION,
                    doc_count=len(st.doc_texts),
                    sources=[],
                    embed_model=st.embedder.name if st.embedder else None,
                    is_demo=True,
                )
            ]
        else:
            items = []
        return CollectionsResponse(
            collections=items,
            default_collection=DEFAULT_COLLECTION,
            vector_store=st.settings.vector_store.lower(),
        )

    @app.delete("/collections/{name}", response_model=DeleteCollectionResponse)
    def delete_collection(name: str) -> DeleteCollectionResponse:
        st: RetrievalState = app.state.retrieval
        if st.collections is None:
            raise HTTPException(status_code=503, detail="Collection store is not configured")
        try:
            st.collections.delete(name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Vector store error: {exc}") from exc
        st.ask_cache.clear()
        return DeleteCollectionResponse(deleted=name)

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(
        files: list[UploadFile] = File(...),  # noqa: B008
        collection: str = Form(...),
        max_words: int = Form(default=150, ge=20, le=1000),
        overlap_words: int = Form(default=30, ge=0, le=500),
        ocr: bool = Form(default=False),
        ocr_provider: Literal["auto", "gemini", "ollama"] = Form(default="auto"),
        ocr_model: str | None = Form(default=None),
        ocr_api_key: str | None = Form(default=None),
        ocr_base_url: str | None = Form(default=None),
        ocr_max_pages: int = Form(default=20, ge=1, le=50),
    ) -> IngestResponse:
        st: RetrievalState = app.state.retrieval
        if st.collections is None or st.embedder is None:
            raise HTTPException(
                status_code=503, detail="Collection store and embedder must be configured"
            )
        if not files:
            raise HTTPException(status_code=400, detail="At least one file is required")
        if overlap_words >= max_words:
            raise HTTPException(
                status_code=400, detail="overlap_words must be smaller than max_words"
            )
        try:
            col_name = validate_collection_name(collection)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if col_name == DEFAULT_COLLECTION:
            raise HTTPException(
                status_code=400, detail=f"Demo collection '{DEFAULT_COLLECTION}' is read-only"
            )

        active_ocr: OCRProvider | None = None
        is_ephemeral_ocr = False
        ocr_secret = ""
        if ocr:
            active_ocr, is_ephemeral_ocr, ocr_secret = _resolve_ocr_provider(
                st, ocr_provider, ocr_model, ocr_api_key, ocr_base_url
            )

        file_results: list[IngestFileResult] = []
        total_parsed = 0
        total_added = 0
        try:
            for upload in files:
                filename = upload.filename or "document.txt"
                data = upload.file.read()
                if len(data) > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File '{filename}' exceeds max size of {MAX_UPLOAD_BYTES} bytes",
                    )
                tracker = _TrackingOCRProvider(active_ocr) if active_ocr is not None else None
                try:
                    chunks = ingest_bytes(
                        data,
                        filename,
                        max_words=max_words,
                        overlap_words=overlap_words,
                        ocr_provider=tracker,
                        ocr_max_pages=ocr_max_pages,
                    )
                except ValueError as exc:
                    raise HTTPException(
                        status_code=400, detail=_sanitize_error(str(exc), ocr_secret)
                    ) from exc
                except (httpx.HTTPError, RuntimeError) as exc:
                    ocr_name = active_ocr.name if active_ocr else "ocr"
                    raise HTTPException(
                        status_code=502,
                        detail=f"OCR backend error ({ocr_name}): "
                        f"{_sanitize_error(str(exc), ocr_secret)}",
                    ) from exc

                try:
                    added = (
                        st.collections.add_chunks(col_name, chunks, st.embedder) if chunks else 0
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                except httpx.HTTPError as exc:
                    raise HTTPException(
                        status_code=502,
                        detail=f"Ingestion backend error ({st.embedder.name}): {exc}",
                    ) from exc

                file_results.append(
                    IngestFileResult(
                        filename=filename,
                        chunks_parsed=len(chunks),
                        chunks_added=added,
                        ocr_used=bool(tracker and tracker.used),
                    )
                )
                total_parsed += len(chunks)
                total_added += added
        finally:
            if is_ephemeral_ocr and active_ocr is not None and hasattr(active_ocr, "close"):
                active_ocr.close()

        if total_parsed == 0:
            raise HTTPException(
                status_code=400,
                detail=(
                    "No extractable text was found in the uploaded file(s). "
                    "If this is a scanned/image-only PDF, run OCR first or upload "
                    "a text-based PDF/TXT/MD."
                ),
            )

        if total_added > 0:
            st.ask_cache.clear()
        col_doc_count = (
            st.collections.get(col_name).doc_count if st.collections.has_collection(col_name) else 0
        )
        return IngestResponse(
            collection=col_name,
            files=file_results,
            total_chunks_added=total_added,
            collection_doc_count=col_doc_count,
        )

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        st: RetrievalState = app.state.retrieval
        col = _get_collection(st, req.collection)
        t0 = time.perf_counter()
        raw_hits, did_rerank, embed_cached = _run_retrieval(
            st, col, req.query, req.top_k, req.mode, req.rerank
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        hits = [
            SearchHit(
                doc_id=doc_id,
                score=round(score, 4),
                text=col.doc_texts.get(doc_id, ""),
                metadata=col.doc_metadata.get(doc_id, {}),
            )
            for doc_id, score in raw_hits
        ]
        return SearchResponse(
            query=req.query,
            mode=req.mode,
            reranked=did_rerank,
            cached=embed_cached,
            latency_ms=latency_ms,
            hits=hits,
            collection=col.name,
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
        col = _get_collection(st, req.collection)
        generator, is_ephemeral, secret = _resolve_generator(st, req)
        # Never cache requests that carry a caller-supplied API key.
        bypass_cache = req.api_key is not None
        cache_key = (
            f"{col.name}|{normalize_text(req.query)}|{req.top_k}|{req.mode}|{req.rerank}"
            f"|{generator.name}|{req.base_url or ''}"
        )

        try:
            if not bypass_cache:
                cached_resp = st.ask_cache.get(cache_key)
                if cached_resp is not None:
                    return cached_resp.model_copy(update={"cached": True, "latency_ms": 0.0})

            t0 = time.perf_counter()
            raw_hits, did_rerank, _ = _run_retrieval(
                st, col, req.query, req.top_k, req.mode, req.rerank
            )
            contexts = [(doc_id, col.doc_texts.get(doc_id, "")) for doc_id, _ in raw_hits]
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
                SearchHit(
                    doc_id=doc_id,
                    score=round(score, 4),
                    text=col.doc_texts.get(doc_id, ""),
                    metadata=col.doc_metadata.get(doc_id, {}),
                )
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
                collection=col.name,
            )
            if not bypass_cache:
                st.ask_cache.set(cache_key, response)
            return response
        finally:
            _close_if_ephemeral(generator, is_ephemeral)

    @app.post("/ask/stream")
    def ask_stream(req: AskRequest) -> StreamingResponse:
        st: RetrievalState = app.state.retrieval
        col = _get_collection(st, req.collection)
        generator, is_ephemeral, secret = _resolve_generator(st, req)

        t0 = time.perf_counter()
        try:
            raw_hits, did_rerank, embed_cached = _run_retrieval(
                st, col, req.query, req.top_k, req.mode, req.rerank
            )
        except Exception:
            _close_if_ephemeral(generator, is_ephemeral)
            raise

        contexts = [(doc_id, col.doc_texts.get(doc_id, "")) for doc_id, _ in raw_hits]
        hits_payload = [
            {
                "doc_id": doc_id,
                "score": round(score, 4),
                "text": col.doc_texts.get(doc_id, ""),
                "metadata": col.doc_metadata.get(doc_id, {}),
            }
            for doc_id, score in raw_hits
        ]

        def event_stream() -> Iterator[str]:
            yield _sse_event(
                "retrieval",
                {
                    "collection": col.name,
                    "mode": req.mode,
                    "reranked": did_rerank,
                    "cached": embed_cached,
                    "hits": hits_payload,
                },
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
