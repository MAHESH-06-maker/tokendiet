"""
metrics.py – Token counting and latency helpers.

NOTE: For the MVP we use whitespace tokenisation as a fast approximation.
      In production, replace count_tokens() with the target LLM's tokeniser
      (e.g., tiktoken for OpenAI models).
"""

from __future__ import annotations

import re
import time
from contextlib import contextmanager
from typing import Generator


# ── Token counting ────────────────────────────────────────────────

def count_tokens(text: str) -> int:
    """
    Fast whitespace-based token count approximation.

    Production note: replace with tiktoken or the HuggingFace tokeniser
    that matches the target LLM to get exact token counts.
    """
    if not text or not text.strip():
        return 0
    # Split on whitespace, filter empty strings
    return len(re.split(r"\s+", text.strip()))


def compression_ratio(original: int, compressed: int) -> float:
    """Return the fraction of tokens removed (0.0 = none removed, 1.0 = all removed)."""
    if original == 0:
        return 0.0
    return round(1.0 - compressed / original, 4)


# ── Latency measurement ───────────────────────────────────────────

@contextmanager
def measure_ms() -> Generator[list[float], None, None]:
    """
    Context manager that appends elapsed milliseconds to a one-element list.

    Usage::

        result = []
        with measure_ms() as elapsed:
            do_work()
        print(elapsed[0])   # milliseconds
    """
    elapsed: list[float] = [0.0]
    start = time.perf_counter()
    try:
        yield elapsed
    finally:
        elapsed[0] = round((time.perf_counter() - start) * 1000, 2)
