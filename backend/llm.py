"""
llm.py – LLM integration with automatic DEMO_MODE fallback.

Behaviour:
  - If OPENAI_API_KEY is set → call OpenAI chat completions.
  - Otherwise → generate a deterministic demo answer from context sentences.

The application must NEVER fail because an API key is missing.

Extension points:
  - TODO: Add Anthropic / Google Gemini provider branches.
  - TODO (Mem0): Inject relevant memories into the system prompt.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


# ── DEMO_MODE answer generator ────────────────────────────────────

def _demo_answer(
    query: str,
    context: str,
    selected_sentences: list[str],
) -> tuple[str, float]:
    """
    Build a deterministic answer without any external API call.

    Strategy:
      1. Pick up to the first 4 selected sentences (most relevant first).
      2. Wrap with a clear disclaimer label.
    """
    if selected_sentences:
        top_sents = selected_sentences[:4]
        body = " ".join(top_sents)
    elif context.strip():
        # Fall back to the beginning of the context
        words = context.split()
        body = " ".join(words[:120]) + ("…" if len(words) > 120 else "")
    else:
        body = "No relevant context was found for your question."

    answer = (
        "[Demo answer generated without an external LLM]\n\n"
        f"{body}"
    )
    return answer, 0.0


# ── OpenAI provider ───────────────────────────────────────────────

def _openai_answer(
    query: str,
    context: str,
) -> tuple[str, float]:
    """Call OpenAI chat completions and return (answer, latency_ms)."""
    try:
        import openai  # lazy import so missing package ≠ crash
    except ImportError:
        logger.warning("openai package not installed – falling back to demo mode.")
        return _demo_answer(query, context, [])

    client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)

    system_prompt = (
        "You are a precise research assistant. "
        "Answer the user's question using ONLY the context provided below. "
        "If the answer is not in the context, say so explicitly. "
        "When information comes from a specific page, cite it as (page N)."
    )
    user_message = f"Context:\n{context}\n\nQuestion: {query}"

    start = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
            max_tokens=512,
        )
        answer = response.choices[0].message.content or ""
    except Exception as exc:
        logger.error("OpenAI API error: %s", exc)
        raise
    finally:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

    return answer, latency_ms


# ── Public function ───────────────────────────────────────────────

def generate_answer(
    query: str,
    context: str,
    selected_sentences: list[str] | None = None,
) -> dict[str, Any]:
    """
    Generate an answer from the supplied context.

    Returns:
        {
          "answer": str,
          "llm_latency_ms": float,
          "demo_mode": bool,
        }
    """
    if selected_sentences is None:
        selected_sentences = []

    demo_mode = settings.demo_mode

    if not demo_mode:
        try:
            answer, latency_ms = _openai_answer(query, context)
            return {
                "answer": answer,
                "llm_latency_ms": latency_ms,
                "demo_mode": False,
            }
        except Exception as exc:
            logger.warning(
                "LLM call failed (%s). Falling back to demo mode.", exc
            )
            demo_mode = True

    answer, latency_ms = _demo_answer(query, context, selected_sentences)
    return {
        "answer": answer,
        "llm_latency_ms": latency_ms,
        "demo_mode": True,
    }
