"""Pydantic request and response schemas for the Persian RAG API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, SecretStr

from persian_rag.rag.collections import DEFAULT_COLLECTION


class HealthResponse(BaseModel):
    status: str
    bm25_docs: int
    dense_docs: int
    dense_provider: str | None = None
    reranker_provider: str | None = None
    generator_provider: str | None = None
    cache_entries: int = 0
    cache_hit_rate: float = 0.0
    vector_store: str = "local"
    collections_count: int = 0


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Persian search query")
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    rerank: bool = False
    collection: str = DEFAULT_COLLECTION


class SearchHit(BaseModel):
    doc_id: str
    score: float
    text: str
    metadata: dict[str, object] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    query: str
    mode: Literal["bm25", "dense", "hybrid"]
    reranked: bool
    cached: bool = False
    latency_ms: float
    hits: list[SearchHit]
    collection: str = DEFAULT_COLLECTION


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Persian question")
    top_k: int = Field(default=5, ge=1, le=10)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    rerank: bool = False
    collection: str = DEFAULT_COLLECTION
    provider: Literal["ollama", "gemini", "openai"] | None = None
    model: str | None = Field(default=None, min_length=1, max_length=128)
    api_key: SecretStr | None = Field(
        default=None,
        description="Transient per-request API key; never logged or persisted.",
    )
    base_url: str | None = Field(default=None, max_length=256)


class OllamaModelItem(BaseModel):
    name: str
    size_bytes: int | None = None
    parameter_size: str | None = None
    family: str | None = None


class OllamaModelsResponse(BaseModel):
    base_url: str
    available: bool
    models: list[OllamaModelItem]
    error: str | None = None


class AskResponse(BaseModel):
    query: str
    answer: str
    citations: list[str]
    abstained: bool
    model: str
    mode: Literal["bm25", "dense", "hybrid"]
    reranked: bool
    cached: bool = False
    latency_ms: float
    hits: list[SearchHit]
    collection: str = DEFAULT_COLLECTION


class CollectionItem(BaseModel):
    name: str
    doc_count: int
    sources: list[str]
    embed_model: str | None = None
    is_demo: bool = False


class CollectionsResponse(BaseModel):
    collections: list[CollectionItem]
    default_collection: str = DEFAULT_COLLECTION
    vector_store: str = "local"


class IngestFileResult(BaseModel):
    filename: str
    chunks_parsed: int
    chunks_added: int
    ocr_used: bool = False


class IngestResponse(BaseModel):
    collection: str
    files: list[IngestFileResult]
    total_chunks_added: int
    collection_doc_count: int


class DeleteCollectionResponse(BaseModel):
    deleted: str
