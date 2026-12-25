"""Pydantic request and response schemas for the Persian RAG API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    bm25_docs: int
    dense_docs: int
    dense_provider: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Persian search query")
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["bm25", "dense"] = "dense"


class SearchHit(BaseModel):
    doc_id: str
    score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    mode: Literal["bm25", "dense"]
    latency_ms: float
    hits: list[SearchHit]
