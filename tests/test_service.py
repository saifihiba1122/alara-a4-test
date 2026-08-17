"""Tests for the stateless SearchService handlers."""

from __future__ import annotations

import pytest

from brain_search.exceptions import QueryError

# ------------------------------------------------------------- write paths --


def test_handle_index_accepts_plain_dicts(service, corpus):
    result = service.handle_index(
        {"documents": [{"id": "new", "content": "freshly indexed", "metadata": {}}]}
    )
    assert result == {"indexed": 1}


def test_handle_index_rejects_missing_documents_key(service):
    with pytest.raises(QueryError):
        service.handle_index({})


def test_handle_index_rejects_non_list_documents(service):
    with pytest.raises(QueryError):
        service.handle_index({"documents": "not a list"})


def test_handle_index_rejects_missing_id(service):
    with pytest.raises(QueryError):
        service.handle_index({"documents": [{"content": "no id"}]})


def test_handle_delete(service):
    result = service.handle_delete({"ids": ["mem-1", "mem-2"]})
    assert result == {"deleted": 2}
    # Deleted docs must not appear in search.
    res = service.handle_search({"query": "memory", "mode": "hybrid"})
    ids = {h["id"] for h in res["hits"]}
    assert "mem-1" not in ids
    assert "mem-2" not in ids


def test_handle_delete_rejects_bad_payload(service):
    with pytest.raises(QueryError):
        service.handle_delete({})


# ------------------------------------------------------------- read paths --


def test_handle_search_returns_paginated_shape(service):
    res = service.handle_search({"query": "memory", "mode": "hybrid", "page": 1, "page_size": 2})
    assert set(res) >= {"hits", "page", "page_size", "total", "total_pages"}
    assert res["page"] == 1
    assert res["page_size"] == 2
    assert len(res["hits"]) <= 2


def test_handle_search_pagination_second_page(service):
    # Index enough docs to span multiple pages.
    service.handle_index(
        {"documents": [{"id": f"n-{i}", "content": f"extra memory doc {i}"} for i in range(20)]}
    )
    res1 = service.handle_search({"query": "memory", "page": 1, "page_size": 5})
    res2 = service.handle_search({"query": "memory", "page": 2, "page_size": 5})
    ids1 = {h["id"] for h in res1["hits"]}
    ids2 = {h["id"] for h in res2["hits"]}
    assert res1["total"] == res2["total"]
    assert ids1.isdisjoint(ids2)


def test_handle_search_clamps_page_size_to_max(config):
    from brain_search import SearchConfig as SC
    from brain_search import build_service

    svc_cfg = SC(embedder_dim=config.embedder_dim, max_page_size=3, default_page_size=2)
    svc = build_service(svc_cfg)
    svc.handle_index(
        {"documents": [{"id": str(i), "content": f"memory doc {i}"} for i in range(10)]}
    )
    res = svc.handle_search({"query": "memory", "page": 1, "page_size": 100})
    assert res["page_size"] == 3
    assert len(res["hits"]) <= 3


def test_handle_search_filters_by_metadata(service):
    res = service.handle_search({"query": "memory", "filters": {"source": "memory"}})
    for hit in res["hits"]:
        assert hit["metadata"]["source"] == "memory"


def test_handle_search_with_numeric_range_filter(service):
    res = service.handle_search(
        {"query": "memory", "filters": {"score": {"$gte": 0.7}}}
    )
    for hit in res["hits"]:
        assert hit["metadata"]["score"] >= 0.7


def test_handle_search_rejects_bad_mode(service):
    with pytest.raises(QueryError):
        service.handle_search({"query": "x", "mode": "bogus"})


def test_handle_search_min_score_filters_results(service):
    full = service.handle_search({"query": "memory", "mode": "hybrid", "page_size": 50})
    if not full["hits"]:
        pytest.skip("no hits to filter")
    top_score = full["hits"][0]["score"]
    res = service.handle_search(
        {"query": "memory", "mode": "hybrid", "min_score": top_score, "page_size": 50}
    )
    for hit in res["hits"]:
        assert hit["score"] >= top_score - 1e-12


def test_handle_stats(service, config):
    stats = service.handle_stats()
    assert stats["count"] == 5
    assert stats["dim"] == config.embedder_dim


def test_handle_search_empty_corpus_returns_empty():
    from brain_search import SearchConfig, build_service

    svc = build_service(SearchConfig(embedder_dim=64))
    res = svc.handle_search({"query": "anything"})
    assert res["hits"] == []
    assert res["total"] == 0


def test_handle_search_no_n_plus_one_fetch(service, monkeypatch):
    """Search must fetch matched documents in a single batch call."""
    calls = {"n": 0}
    original_fetch = service.index.fetch

    def counting_fetch(ids):
        calls["n"] += 1
        return original_fetch(ids)

    monkeypatch.setattr(service.index, "fetch", counting_fetch)
    service.handle_search({"query": "memory", "mode": "hybrid", "page_size": 5})
    assert calls["n"] == 1
