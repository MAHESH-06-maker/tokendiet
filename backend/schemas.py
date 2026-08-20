"""
schemas.py – Pydantic request / response schemas.

These are the API contracts between the frontend and backend.
Keep them separate from DB models so each can evolve independently.
"""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


# ── Upload ────────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks_created: int
    file_type: str
    message: str = "File ingested successfully."


# ── Query ─────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question")
    compression_mode: str = Field(
        default="auto",
        description="'auto' | 'always' | 'bypass'",
    )
    max_context_tokens: int = Field(default=900, ge=100, le=8000)
    top_k: int = Field(default=5, ge=1, le=20)


class Citation(BaseModel):
    filename: str
    page_number: Optional[int]
    chunk_id: str
    similarity_score: Optional[float] = None


class MetricsResponse(BaseModel):
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    compression_ratio: float
    retrieval_latency_ms: float
    compression_latency_ms: float
    llm_latency_ms: float
    total_latency_ms: float
    compression_skipped: bool
    fallback_used: bool
    fallback_reason: Optional[str] = None
    compression_reason: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    original_context: str
    compressed_context: str
    selected_sentences: list[str]
    removed_sentences: list[str]
    metrics: MetricsResponse
    demo_mode: bool
    mode_used: str            # 'baseline' | 'tokendiet'


# ── Comparison ────────────────────────────────────────────────────

class ComparisonRequest(BaseModel):
    query: str = Field(..., min_length=1)
    max_context_tokens: int = Field(default=900, ge=100, le=8000)
    top_k: int = Field(default=5, ge=1, le=20)


class ComparisonResponse(BaseModel):
    baseline: QueryResponse
    tokendiet: QueryResponse
    token_savings: int
    latency_overhead_ms: float
    explanation: str


# ── Health ────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    database: str
    mode: str               # 'demo' | 'llm'
    embedding_model: str
