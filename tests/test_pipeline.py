"""Tests for text normalisation and tokenisation."""

from __future__ import annotations

import pytest

from brain_search.pipeline import normalize, tokenize, tokenize_batch


def test_normalize_lowercases_and_strips_accents():
    assert normalize("Café Résumé") == "cafe resume"


def test_normalize_rejects_non_string():
    with pytest.raises(TypeError):
        normalize(123)  # type: ignore[arg-type]


def test_tokenize_splits_on_punctuation_and_case():
    tokens = tokenize("Hello, World! Hello_AGAIN")
    assert "hello" in tokens
    assert "world" in tokens
    assert "again" in tokens
    assert "_" not in tokens


def test_tokenize_removes_stopwords_by_default():
    tokens = tokenize("the quick brown fox jumps over the lazy dog")
    assert "the" not in tokens
    assert "quick" in tokens
    assert "fox" in tokens


def test_tokenize_keeps_stopwords_when_disabled():
    tokens = tokenize("the fox", remove_stopwords=False)
    assert "the" in tokens
    assert "fox" in tokens


def test_tokenize_handles_empty_and_whitespace():
    assert tokenize("") == []
    assert tokenize("   \t\n ") == []


def test_tokenize_batch_preserves_order():
    batch = tokenize_batch(["hello world", "goodbye moon"])
    assert batch == [["hello", "world"], ["goodbye", "moon"]]


def test_tokenize_is_deterministic():
    assert tokenize("Episodic Memory") == tokenize("episodic memory")
