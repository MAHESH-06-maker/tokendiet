"""
compressor.py – Adaptive context compression engine.

Algorithm (local, no LLM calls):
  1. Split retrieved chunks into sentences.
  2. Score each sentence using:
       a) Query-term word overlap (tf-style)
       b) Cosine similarity between sentence and query embeddings
       c) Evidence bonuses (numbers, dates, units, negations, technical terms)
       d) Penalty for near-duplicate sentences
  3. Select highest-scoring sentences up to max_context_tokens.
  4. Restore original document order.
  5. Validate the result (Quality Guardian).

Extension points:
  - TODO (Cross-Encoder): Replace embedding cosine scoring (step 2b) with a
    cross-encoder reranker when CROSS_ENCODER_ENABLED=true.
  - TODO (Images): After sentence selection, append relevant image captions
    that were embedded alongside text chunks.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from backend.config import get_settings
from backend.embedding import embed_texts
from backend.metrics import count_tokens

logger = logging.getLogger(__name__)
settings = get_settings()


# ── Constants ─────────────────────────────────────────────────────

NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor", "without", "cannot", "can't",
    "won't", "doesn't", "isn't", "aren't", "wasn't", "weren't", "didn't",
    "don't", "hasn't", "haven't", "shouldn't", "wouldn't", "couldn't",
    "mustn't", "except", "unless",
}

# Regex patterns for evidence detection
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
DATE_RE = re.compile(
    r"\b(?:\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}|\d{4}[\/\-]\d{2}[\/\-]\d{2}"
    r"|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?"
    r"|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?"
    r"|dec(?:ember)?)\s+\d{1,2},?\s+\d{4}|\d{4})\b",
    re.IGNORECASE,
)
UNIT_RE = re.compile(
    r"\b(?:kg|g|mg|lb|oz|km|m|cm|mm|mi|ft|in|l|ml|ms|ns|µs|s|min|hr|"
    r"hour|day|week|month|year|%|percent|usd|eur|gbp|\$|€|£|"
    r"gb|mb|kb|tb|mhz|ghz|rpm|psi|pa|bar|atm|°[cf]|celsius|fahrenheit|"
    r"watt|kwh|volt|amp|ohm|hz|bps|mbps|gbps)\b",
    re.IGNORECASE,
)


# ── Sentence splitter ─────────────────────────────────────────────

def split_into_sentences(text: str) -> list[str]:
    """
    Simple rule-based sentence splitter.

    Splits on '.', '!', '?' followed by whitespace + uppercase,
    without pulling in NLTK as a dependency for the MVP.
    """
    # Normalise line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Protect common abbreviations from splitting
    text = re.sub(r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|i\.e|e\.g)\.", r"\1<DOT>", text)
    # Split on sentence-terminal punctuation
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\"\'])", text)
    # Restore protected dots
    sentences = [s.replace("<DOT>", ".").strip() for s in sentences]
    return [s for s in sentences if len(s.split()) >= 3]


# ── Scoring helpers ───────────────────────────────────────────────

def _term_overlap_score(sentence: str, query_terms: set[str]) -> float:
    """Normalised fraction of query terms present in the sentence."""
    if not query_terms:
        return 0.0
    sent_words = set(re.findall(r"\b\w+\b", sentence.lower()))
    overlap = sent_words & query_terms
    return len(overlap) / len(query_terms)


def _evidence_bonus(sentence: str) -> float:
    """Extra score for sentences containing important evidence."""
    bonus = 0.0
    if NUMBER_RE.search(sentence):
        bonus += 0.15
    if DATE_RE.search(sentence):
        bonus += 0.10
    if UNIT_RE.search(sentence):
        bonus += 0.10
    # Negation — crucial for factual accuracy
    sent_lower = sentence.lower()
    sent_words = set(re.findall(r"\b\w+\b", sent_lower))
    if sent_words & NEGATION_WORDS:
        bonus += 0.12
    return min(bonus, 0.40)  # cap total bonus


def _technical_term_bonus(sentence: str, query_terms: set[str]) -> float:
    """Bonus for sentences containing technical terms found in the query."""
    # Technical terms: words >5 chars that appear in the query
    tech_terms = {t for t in query_terms if len(t) > 5}
    if not tech_terms:
        return 0.0
    sent_lower = sentence.lower()
    hits = sum(1 for t in tech_terms if t in sent_lower)
    return min(hits * 0.05, 0.20)


def _similarity_to_others(
    embedding: np.ndarray,
    other_embeddings: list[np.ndarray],
) -> float:
    """Max cosine similarity of one embedding to a list of others."""
    if not other_embeddings:
        return 0.0
    matrix = np.vstack(other_embeddings)
    sims = cosine_similarity(embedding.reshape(1, -1), matrix)[0]
    return float(sims.max())


# ── Compression gate ──────────────────────────────────────────────

def compression_gate(
    context: str,
    mode: str = "auto",
    threshold: int | None = None,
) -> tuple[bool, str]:
    """
    Decide whether compression should be applied.

    Returns:
        (should_compress: bool, reason: str)
    """
    if mode == "bypass":
        return False, "bypass_requested"

    if mode == "always":
        return True, "always_compress_requested"

    # Auto mode
    effective_threshold = threshold or settings.COMPRESSION_THRESHOLD
    token_count = count_tokens(context)
    sentences = split_into_sentences(context)

    if token_count < effective_threshold:
        return False, "context_already_short"

    if len(sentences) < 2:
        return False, "too_few_sentences"

    return True, "compression_applied"


# ── Main compressor ───────────────────────────────────────────────

def compress_context(
    query: str,
    retrieved_chunks: list[dict[str, Any]],
    max_context_tokens: int = 900,
    mode: str = "auto",
) -> dict[str, Any]:
    """
    Compress retrieved RAG context for the given query.

    Args:
        query: The user's question.
        retrieved_chunks: Chunks returned by retrieval (list of dicts).
        max_context_tokens: Target budget in tokens.
        mode: 'auto' | 'always' | 'bypass'

    Returns a dict with:
        compressed_text, selected_sentences, removed_sentences,
        original_tokens, compressed_tokens, compression_ratio,
        tokens_saved, reason
    """
    # ── Build full context ────────────────────────────────────────
    from backend.retrieval import format_chunks_as_context
    full_context = format_chunks_as_context(retrieved_chunks)
    original_tokens = count_tokens(full_context)

    # ── Compression gate ──────────────────────────────────────────
    should_compress, gate_reason = compression_gate(full_context, mode=mode)

    if not should_compress:
        return {
            "compressed_text": full_context,
            "selected_sentences": split_into_sentences(full_context),
            "removed_sentences": [],
            "original_tokens": original_tokens,
            "compressed_tokens": original_tokens,
            "compression_ratio": 0.0,
            "tokens_saved": 0,
            "reason": gate_reason,
        }

    # ── Sentence splitting ────────────────────────────────────────
    # Track sentence → (chunk_index, sentence_within_chunk) for ordering
    indexed_sentences: list[tuple[int, int, str]] = []
    for chunk_idx, chunk in enumerate(retrieved_chunks):
        sents = split_into_sentences(chunk["content"])
        for sent_idx, sent in enumerate(sents):
            indexed_sentences.append((chunk_idx, sent_idx, sent))

    if len(indexed_sentences) < 2:
        return {
            "compressed_text": full_context,
            "selected_sentences": [s for _, _, s in indexed_sentences],
            "removed_sentences": [],
            "original_tokens": original_tokens,
            "compressed_tokens": original_tokens,
            "compression_ratio": 0.0,
            "tokens_saved": 0,
            "reason": "too_few_sentences",
        }

    sentences_text = [s for _, _, s in indexed_sentences]

    # ── Embeddings ────────────────────────────────────────────────
    # TODO (Cross-Encoder): Replace embedding cosine scoring with:
    #   from backend.embedding import rerank
    #   ce_scores = rerank(query, sentences_text)  # when CROSS_ENCODER_ENABLED
    from backend.embedding import embed_query
    query_embedding = np.array(embed_query(query))
    sentence_embeddings_raw = embed_texts(sentences_text)
    sentence_embeddings = [np.array(e) for e in sentence_embeddings_raw]

    # Cosine similarity: query vs each sentence
    sent_matrix = np.vstack(sentence_embeddings)
    cos_scores = cosine_similarity(query_embedding.reshape(1, -1), sent_matrix)[0]

    # ── Query term extraction ─────────────────────────────────────
    STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "to", "of", "in", "on",
        "at", "by", "for", "with", "about", "against", "between", "into",
        "through", "during", "before", "after", "above", "below", "from",
        "up", "down", "out", "off", "over", "under", "then", "once",
        "and", "but", "or", "nor", "so", "yet", "both", "either", "neither",
        "not", "only", "own", "same", "than", "too", "very", "just", "how",
        "what", "which", "who", "when", "where", "why",
    }
    query_terms = {
        w.lower()
        for w in re.findall(r"\b\w+\b", query)
        if w.lower() not in STOPWORDS and len(w) > 2
    }

    # ── Score each sentence ───────────────────────────────────────
    scores: list[float] = []
    for i, sent in enumerate(sentences_text):
        term_score = _term_overlap_score(sent, query_terms)
        cos_score = float(cos_scores[i])
        evidence = _evidence_bonus(sent)
        tech = _technical_term_bonus(sent, query_terms)
        # Weighted combination
        raw_score = (
            0.40 * cos_score
            + 0.35 * term_score
            + evidence
            + tech
        )
        scores.append(raw_score)

    # ── Greedy selection with redundancy penalty ──────────────────
    sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    selected_indices: list[int] = []
    selected_embeddings: list[np.ndarray] = []
    token_budget = 0
    REDUNDANCY_THRESHOLD = 0.88  # cosine similarity above this → skip

    for idx in sorted_indices:
        sent = sentences_text[idx]
        tokens_needed = count_tokens(sent)

        # Skip near-duplicates
        if selected_embeddings:
            sim = _similarity_to_others(sentence_embeddings[idx], selected_embeddings)
            if sim > REDUNDANCY_THRESHOLD:
                continue

        if token_budget + tokens_needed > max_context_tokens:
            # Try to fit shorter sentences first; break when no more fit
            if token_budget >= max_context_tokens * 0.90:
                break
            continue

        selected_indices.append(idx)
        selected_embeddings.append(sentence_embeddings[idx])
        token_budget += tokens_needed

    # ── Restore original document order ──────────────────────────
    selected_indices_ordered = sorted(
        selected_indices,
        key=lambda i: (indexed_sentences[i][0], indexed_sentences[i][1]),
    )

    selected_set = set(selected_indices_ordered)
    selected_sentences = [sentences_text[i] for i in selected_indices_ordered]
    removed_sentences = [
        sentences_text[i]
        for i in range(len(sentences_text))
        if i not in selected_set
    ]

    compressed_text = " ".join(selected_sentences)
    compressed_tokens = count_tokens(compressed_text)
    from backend.metrics import compression_ratio
    ratio = compression_ratio(original_tokens, compressed_tokens)

    return {
        "compressed_text": compressed_text,
        "selected_sentences": selected_sentences,
        "removed_sentences": removed_sentences,
        "original_tokens": original_tokens,
        "compressed_tokens": compressed_tokens,
        "compression_ratio": ratio,
        "tokens_saved": max(0, original_tokens - compressed_tokens),
        "reason": gate_reason,
    }


# ── Quality Guardian ──────────────────────────────────────────────

def validate_compression(
    query: str,
    original_context: str,
    compression_result: dict[str, Any],
) -> tuple[bool, str]:
    """
    Validate that compressed context still satisfies quality constraints.

    Returns:
        (is_valid: bool, reason: str)
    """
    compressed = compression_result["compressed_text"]
    selected = compression_result["selected_sentences"]

    if not compressed or not compressed.strip():
        return False, "compressed_context_empty"

    if not selected:
        return False, "no_sentences_selected"

    # Ensure query terms are not completely lost
    STOPWORDS = {"the", "a", "an", "is", "are", "was", "of", "in", "on",
                 "at", "by", "for", "to", "and", "or", "but"}
    query_terms = {
        w.lower()
        for w in re.findall(r"\b\w+\b", query)
        if w.lower() not in STOPWORDS and len(w) > 2
    }
    compressed_lower = compressed.lower()
    present_terms = {t for t in query_terms if t in compressed_lower}

    if query_terms and len(present_terms) / len(query_terms) < 0.3:
        return False, "important_query_terms_missing"

    # Compressed context should not be absurdly shorter than the query
    if count_tokens(compressed) < max(3, count_tokens(query) // 2):
        return False, "compressed_context_too_short"

    # Check that numbers from query are preserved when they appear in original
    query_numbers = set(NUMBER_RE.findall(query))
    if query_numbers:
        original_numbers = set(NUMBER_RE.findall(original_context))
        query_nums_in_original = query_numbers & original_numbers
        if query_nums_in_original:
            compressed_numbers = set(NUMBER_RE.findall(compressed))
            if not (query_nums_in_original & compressed_numbers):
                return False, "query_numbers_lost_in_compression"

    return True, "validation_passed"
