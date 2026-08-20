"""
embedding.py – Singleton sentence-transformer model wrapper.

The model is loaded ONCE at startup to avoid repeated disk I/O on
every request. This is critical for demo latency.

Extension points:
  - TODO (Images): Add embed_images() using CLIP or similar vision encoder.
  - TODO (Cross-Encoder): Add rerank(query, passages) using a cross-encoder model.
"""

from __future__ import annotations

import logging
from typing import Optional

from sentence_transformers import SentenceTransformer

from backend.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# ── Module-level singleton ────────────────────────────────────────
_model: Optional[SentenceTransformer] = None


def _load_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info("Loading embedding model: %s", settings.EMBEDDING_MODEL)
        _model = SentenceTransformer(settings.EMBEDDING_MODEL)
        logger.info("Embedding model loaded successfully.")
    return _model


def get_model() -> SentenceTransformer:
    """Return the loaded model (loads on first call)."""
    return _load_model()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of texts and return a list of float vectors.

    Uses batch encoding for efficiency.
    """
    model = get_model()
    if not texts:
        return []
    vectors = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return [v.tolist() for v in vectors]


def embed_query(query: str) -> list[float]:
    """Embed a single query string."""
    results = embed_texts([query])
    return results[0] if results else []


# ── Optional Cross-Encoder reranker ──────────────────────────────
# TODO (Cross-Encoder): Uncomment and install cross-encoder dependencies.
#
# from sentence_transformers import CrossEncoder
# _cross_encoder: Optional[CrossEncoder] = None
#
# def rerank(query: str, passages: list[str]) -> list[float]:
#     """Rerank passages with a cross-encoder and return scores."""
#     global _cross_encoder
#     if settings.CROSS_ENCODER_ENABLED:
#         if _cross_encoder is None:
#             _cross_encoder = CrossEncoder(settings.CROSS_ENCODER_MODEL)
#         pairs = [[query, p] for p in passages]
#         return _cross_encoder.predict(pairs).tolist()
#     # Fallback: return embedding cosine scores instead
#     return []
