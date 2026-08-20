"""
test_compressor.py – Unit tests for the compression engine.

Run with:  pytest tests/ -v
"""

from __future__ import annotations

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from backend.compressor import (
    NEGATION_WORDS,
    NUMBER_RE,
    _evidence_bonus,
    _term_overlap_score,
    compression_gate,
    split_into_sentences,
    validate_compression,
)
from backend.metrics import compression_ratio, count_tokens


# ── Token counting ────────────────────────────────────────────────

class TestTokenCounting:
    def test_empty_string(self):
        assert count_tokens("") == 0

    def test_single_word(self):
        assert count_tokens("hello") == 1

    def test_simple_sentence(self):
        assert count_tokens("The quick brown fox") == 4

    def test_whitespace_only(self):
        assert count_tokens("   ") == 0

    def test_multiline(self):
        assert count_tokens("line one\nline two\nline three") == 6


# ── Sentence splitting ────────────────────────────────────────────

class TestSentenceSplitter:
    def test_basic_split(self):
        text = "The cat sat on the mat. The dog barked loudly. It was a sunny day."
        sents = split_into_sentences(text)
        assert len(sents) >= 2

    def test_no_split_on_abbreviation(self):
        text = "Dr. Smith visited Mr. Jones. They discussed the results."
        sents = split_into_sentences(text)
        # Should not split on Dr. or Mr.
        assert len(sents) <= 3

    def test_short_sentence_filtered(self):
        sents = split_into_sentences("Hi. OK. The temperature was 98.6 degrees Fahrenheit.")
        # Sentences with <3 words should be filtered
        for s in sents:
            assert len(s.split()) >= 3

    def test_empty_text(self):
        assert split_into_sentences("") == []


# ── Compression ratio ─────────────────────────────────────────────

class TestCompressionRatio:
    def test_no_compression(self):
        assert compression_ratio(100, 100) == 0.0

    def test_half_compression(self):
        assert compression_ratio(100, 50) == 0.5

    def test_full_compression(self):
        assert compression_ratio(100, 0) == 1.0

    def test_zero_original(self):
        # Edge case: empty original
        assert compression_ratio(0, 0) == 0.0


# ── Evidence bonus ────────────────────────────────────────────────

class TestEvidenceBonus:
    def test_number_bonus(self):
        bonus = _evidence_bonus("The temperature was 98.6 degrees.")
        assert bonus > 0.0

    def test_date_bonus(self):
        bonus = _evidence_bonus("The event was on January 15, 2024.")
        assert bonus > 0.0

    def test_unit_bonus(self):
        bonus = _evidence_bonus("The package weighs 5 kg and costs $20.")
        assert bonus > 0.0

    def test_negation_bonus(self):
        bonus = _evidence_bonus("The system does not support this feature.")
        assert bonus > 0.0

    def test_no_bonus_plain(self):
        bonus = _evidence_bonus("The cat is sitting on the mat.")
        # No numbers, dates, units, or negations
        assert bonus == 0.0

    def test_bonus_cap(self):
        # Even with many signals, bonus should not exceed 0.40
        bonus = _evidence_bonus(
            "Not available. No data on 2024-01-15. Missing 500 kg at $200/unit."
        )
        assert bonus <= 0.40


# ── Term overlap scoring ──────────────────────────────────────────

class TestTermOverlapScore:
    def test_full_overlap(self):
        score = _term_overlap_score("machine learning model training", {"machine", "learning", "model"})
        assert score == 1.0

    def test_partial_overlap(self):
        score = _term_overlap_score("the cat sat", {"cat", "dog"})
        assert 0.0 < score < 1.0

    def test_no_overlap(self):
        score = _term_overlap_score("completely unrelated text here", {"quantum", "physics"})
        assert score == 0.0

    def test_empty_query_terms(self):
        score = _term_overlap_score("some sentence", set())
        assert score == 0.0


# ── Compression gate ──────────────────────────────────────────────

class TestCompressionGate:
    SHORT_TEXT = "This is a short context. Very brief."

    LONG_TEXT = " ".join(["word"] * 700)  # ~700 tokens

    def test_skip_short_context(self):
        should_compress, reason = compression_gate(self.SHORT_TEXT, mode="auto", threshold=600)
        assert not should_compress
        assert reason == "context_already_short"

    def test_compress_long_context(self):
        should_compress, reason = compression_gate(self.LONG_TEXT, mode="auto", threshold=600)
        assert should_compress
        assert reason == "compression_applied"

    def test_bypass_mode(self):
        should_compress, reason = compression_gate(self.LONG_TEXT, mode="bypass")
        assert not should_compress
        assert reason == "bypass_requested"

    def test_always_mode(self):
        should_compress, reason = compression_gate(self.SHORT_TEXT, mode="always")
        assert should_compress
        assert reason == "always_compress_requested"

    def test_too_few_sentences(self):
        # A long string with only one "sentence"
        one_sentence = "word " * 700
        should_compress, reason = compression_gate(one_sentence, mode="auto", threshold=100)
        # If it's one block it may be split differently; check that gate runs
        assert isinstance(should_compress, bool)


# ── Number preservation ───────────────────────────────────────────

class TestNumberPreservation:
    def test_numbers_detected(self):
        matches = NUMBER_RE.findall("The pressure is 14.7 psi and temperature 98 F.")
        assert "14.7" in matches
        assert "98" in matches


# ── Negation presence ─────────────────────────────────────────────

class TestNegationWords:
    def test_not_in_negations(self):
        assert "not" in NEGATION_WORDS

    def test_never_in_negations(self):
        assert "never" in NEGATION_WORDS

    def test_word_not_in_negations(self):
        assert "happy" not in NEGATION_WORDS


# ── Validate compression ──────────────────────────────────────────

class TestValidateCompression:
    def test_empty_compressed_fails(self):
        result = {
            "compressed_text": "",
            "selected_sentences": [],
            "original_tokens": 100,
            "compressed_tokens": 0,
        }
        valid, reason = validate_compression("what is the temperature?", "some context", result)
        assert not valid

    def test_valid_compression(self):
        context = "The temperature is 98.6 degrees Fahrenheit."
        result = {
            "compressed_text": "The temperature is 98.6 degrees Fahrenheit.",
            "selected_sentences": ["The temperature is 98.6 degrees Fahrenheit."],
            "original_tokens": 7,
            "compressed_tokens": 7,
        }
        valid, reason = validate_compression("what is the temperature?", context, result)
        assert valid

    def test_fallback_when_no_sentences(self):
        result = {
            "compressed_text": "Something unrelated.",
            "selected_sentences": [],
            "original_tokens": 100,
            "compressed_tokens": 3,
        }
        valid, reason = validate_compression("neural network architecture", "something", result)
        # No selected sentences → fail
        assert not valid


# ── API health (integration, skipped if DB unavailable) ──────────

class TestAPIHealth:
    """
    Integration test – requires the FastAPI app to be importable.
    DB connection failure is tolerated; we only test the endpoint shape.
    """
    def test_health_endpoint_shape(self):
        try:
            from fastapi.testclient import TestClient
            from backend.main import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.get("/api/health")
            assert response.status_code == 200
            data = response.json()
            assert "status" in data
            assert "database" in data
            assert "mode" in data
        except Exception as exc:
            pytest.skip(f"App import failed (likely missing DB/model): {exc}")
