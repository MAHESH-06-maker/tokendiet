"""
models.py – SQLAlchemy-free data classes (simple Python dataclasses).

We use plain dataclasses + psycopg2 to keep the stack minimal
and easy to understand for a student team.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class Document:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    filename: str = ""
    file_type: str = ""          # 'pdf' | 'txt'
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class Chunk:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str = ""
    filename: str = ""
    page_number: int | None = None
    chunk_index: int = 0
    content: str = ""
    embedding: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class CompressionLog:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    query: str = ""
    original_tokens: int = 0
    compressed_tokens: int = 0
    compression_ratio: float = 0.0
    retrieval_latency_ms: float = 0.0
    compression_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    compression_skipped: bool = False
    fallback_used: bool = False
    created_at: datetime = field(default_factory=datetime.utcnow)

    # TODO (Images): Add image_assets_used: list[str] = field(default_factory=list)
    # TODO (Mem0): Add memory_hits: int = 0
