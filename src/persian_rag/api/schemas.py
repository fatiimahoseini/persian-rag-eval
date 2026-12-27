"""Pydantic request and response schemas for the Persian RAG API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    bm25_docs: int
    dense_docs: int
    dense_provider: str | None = None
    reranker_provider: str | None = None
    generator_provider: str | None = None
    cache_entries: int = 0
    cache_hit_rate: float = 0.0


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Persian search query")
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    rerank: bool = False


class SearchHit(BaseModel):
    doc_id: str
    score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    mode: Literal["bm25", "dense", "hybrid"]
    reranked: bool
    cached: bool = False
    latency_ms: float
    hits: list[SearchHit]


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Persian question")
    top_k: int = Field(default=5, ge=1, le=10)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    rerank: bool = False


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
