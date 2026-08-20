"""
retrieval.py – Vector similarity retrieval from pgvector.

Extension points:
  - TODO (Hybrid search): Combine pgvector similarity with PostgreSQL
    full-text search (tsvector / tsquery) for better recall on rare terms.
  - TODO (Mem0): Before vector retrieval, pull relevant memories from Mem0
    and prepend them to the retrieved chunks.
  - TODO (Cross-Encoder): After retrieval, optionally rerank with a cross-encoder.
"""

from __future__ import annotations

import logging
from typing import Any

from backend.database import get_db
from backend.embedding import embed_query

logger = logging.getLogger(__name__)


# ── Primary retrieval ─────────────────────────────────────────────

def retrieve_chunks(
    query: str,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], list[float]]:
    """
    Retrieve the top-k most similar chunks using cosine similarity.

    Returns:
        (chunks, query_embedding_vector)

    Each chunk dict has:
      id, document_id, filename, page_number, chunk_index,
      content, similarity_score
    """
    query_embedding = embed_query(query)
    embedding_str = "[" + ",".join(f"{v:.6f}" for v in query_embedding) + "]"

    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    id,
                    document_id,
                    filename,
                    page_number,
                    chunk_index,
                    content,
                    1 - (embedding <=> %s::vector) AS similarity_score
                FROM chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (embedding_str, embedding_str, top_k),
            )
            rows = cur.fetchall()
            columns = [desc[0] for desc in cur.description]

    chunks = [dict(zip(columns, row)) for row in rows]

    if not chunks:
        logger.warning("No chunks found in the database for query: %s", query[:80])

    return chunks, query_embedding


# ── Hybrid retrieval placeholder ──────────────────────────────────

def hybrid_search(
    query: str,
    query_embedding: list[float],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """
    TODO (Hybrid search): Combine vector similarity with full-text search.

    Planned implementation:
      1. Run pgvector cosine search (as above).
      2. Run PostgreSQL tsvector search:
             WHERE to_tsvector('english', content) @@ plainto_tsquery(%s)
      3. Merge results using Reciprocal Rank Fusion (RRF).
      4. Return unified top-k list.

    For the MVP this simply delegates to vector-only retrieval.
    """
    logger.debug("hybrid_search called – falling back to vector-only retrieval.")
    chunks, _ = retrieve_chunks(query, top_k=top_k)
    return chunks


# ── Chunk formatting helpers ──────────────────────────────────────

def format_chunks_as_context(chunks: list[dict[str, Any]]) -> str:
    """Join retrieved chunks into a single context string."""
    parts = []
    for i, c in enumerate(chunks, start=1):
        page_info = f" (page {c['page_number']})" if c.get("page_number") else ""
        parts.append(f"[Chunk {i} – {c['filename']}{page_info}]\n{c['content']}")
    return "\n\n".join(parts)
