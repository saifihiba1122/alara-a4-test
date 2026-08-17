"""Tests for SearchConfig validation and environment loading."""

from __future__ import annotations

import pytest

from brain_search.config import SearchConfig


def test_defaults_are_sane():
    cfg = SearchConfig()
    assert cfg.embedder_dim == 1024
    assert cfg.batch_size > 0
    assert 0.0 <= cfg.hybrid_semantic_weight <= 1.0
    assert cfg.default_page_size <= cfg.max_page_size


@pytest.mark.parametrize(
    "kwargs",
    [
        {"embedder_dim": 0},
        {"batch_size": 0},
        {"hybrid_semantic_weight": 1.5},
        {"hybrid_semantic_weight": -0.1},
        {"max_page_size": 0},
        {"default_page_size": 0},
        {"default_page_size": 1000, "max_page_size": 1},
        {"bm25_k1": -1},
        {"bm25_b": 1.5},
        {"rrf_k": 0},
    ],
)
def test_invalid_config_raises(kwargs):
    with pytest.raises(ValueError):
        SearchConfig(**kwargs)


def test_paginate_uses_defaults_when_none():
    cfg = SearchConfig()
    page, size = cfg.paginate(None, None)
    assert page == 1
    assert size == cfg.default_page_size


def test_paginate_clamps_page_size():
    cfg = SearchConfig(default_page_size=5, max_page_size=10)
    _, size = cfg.paginate(1, 999)
    assert size == 10


def test_paginate_rejects_invalid_page():
    cfg = SearchConfig()
    with pytest.raises(ValueError):
        cfg.paginate(0, 5)
    with pytest.raises(ValueError):
        cfg.paginate(1, 0)


def test_clamp_top_k_defaults_to_max():
    cfg = SearchConfig(max_top_k=50)
    assert cfg.clamp_top_k(None) == 50


def test_clamp_top_k_clamps_and_validates():
    cfg = SearchConfig(max_top_k=50)
    assert cfg.clamp_top_k(1000) == 50
    assert cfg.clamp_top_k(5) == 5
    with pytest.raises(ValueError):
        cfg.clamp_top_k(0)


def test_from_env_reads_variables(monkeypatch):
    env = {
        "BRAIN_SEARCH_EMBEDDER_DIM": "64",
        "BRAIN_SEARCH_BATCH_SIZE": "8",
        "BRAIN_SEARCH_MAX_TOP_K": "10",
        "BRAIN_SEARCH_DEFAULT_PAGE_SIZE": "2",
        "BRAIN_SEARCH_MAX_PAGE_SIZE": "4",
        "BRAIN_SEARCH_RRF_K": "30",
        "BRAIN_SEARCH_HYBRID_SEMANTIC_WEIGHT": "0.3",
        "BRAIN_SEARCH_MIN_SCORE": "0.01",
        "BRAIN_SEARCH_COLLECTION": "env-brain",
        "BRAIN_SEARCH_QDRANT_URL": "http://localhost:6333",
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    cfg = SearchConfig.from_env()
    assert cfg.embedder_dim == 64
    assert cfg.batch_size == 8
    assert cfg.max_top_k == 10
    assert cfg.default_page_size == 2
    assert cfg.max_page_size == 4
    assert cfg.rrf_k == 30
    assert cfg.hybrid_semantic_weight == 0.3
    assert cfg.min_score == 0.01
    assert cfg.collection == "env-brain"
    assert cfg.qdrant_url == "http://localhost:6333"


def test_from_env_ignores_blank_strings(monkeypatch):
    monkeypatch.setenv("BRAIN_SEARCH_QDRANT_URL", "")
    cfg = SearchConfig.from_env()
    assert cfg.qdrant_url is None


def test_from_env_rejects_non_integer(monkeypatch):
    monkeypatch.setenv("BRAIN_SEARCH_EMBEDDER_DIM", "not-a-number")
    with pytest.raises(ValueError):
        SearchConfig.from_env()
