"""
config.py – Centralised settings for TokenDiet RAG.

All tuneable parameters live here; load them from environment
variables so no secret is ever hard-coded.
"""

import os
from functools import lru_cache

from dotenv import load_dotenv

# Load .env if present (development convenience)
load_dotenv()


class Settings:
    # ── Database ──────────────────────────────────────────────────
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "postgresql://tokendiet:tokendiet_pass@localhost:5432/tokendiet_db",
    )

    # ── Embedding model ───────────────────────────────────────────
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "384"))

    # ── Chunking ──────────────────────────────────────────────────
    CHUNK_SIZE_WORDS: int = 400          # target words per chunk
    CHUNK_OVERLAP_WORDS: int = 40        # word overlap between chunks

    # ── Retrieval ────────────────────────────────────────────────
    DEFAULT_TOP_K: int = 5
    DEFAULT_MAX_CONTEXT_TOKENS: int = 900

    # ── Compression gate ──────────────────────────────────────────
    # Context shorter than this threshold is sent unchanged.
    COMPRESSION_THRESHOLD: int = int(os.getenv("COMPRESSION_THRESHOLD", "600"))

    # ── LLM ───────────────────────────────────────────────────────
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # TODO (future): Add ANTHROPIC_API_KEY, GOOGLE_API_KEY, etc.

    # ── Cross-Encoder (optional) ──────────────────────────────────
    CROSS_ENCODER_ENABLED: bool = (
        os.getenv("CROSS_ENCODER_ENABLED", "false").lower() == "true"
    )
    CROSS_ENCODER_MODEL: str = os.getenv(
        "CROSS_ENCODER_MODEL",
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
    )

    # ── Application ───────────────────────────────────────────────
    APP_HOST: str = os.getenv("APP_HOST", "0.0.0.0")
    APP_PORT: int = int(os.getenv("APP_PORT", "8000"))
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"

    # ── Derived flags ─────────────────────────────────────────────
    @property
    def demo_mode(self) -> bool:
        """True when no LLM API key is configured."""
        return not bool(self.OPENAI_API_KEY)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
