"""Tests for the object-construction factory."""

from __future__ import annotations

import pytest

from brain_search import SearchConfig
from brain_search.backend import InMemorySearchBackend
from brain_search.factory import build_backend, build_service


def test_build_backend_memory_default():
    be = build_backend(SearchConfig(embedder_dim=32))
    assert isinstance(be, InMemorySearchBackend)


def test_build_backend_unknown_kind_raises():
    with pytest.raises(ValueError):
        build_backend(SearchConfig(embedder_dim=32), kind="redis")  # type: ignore[arg-type]


def test_build_service_wires_index_and_service():
    svc = build_service(SearchConfig(embedder_dim=32))
    assert svc.index.embedder.dim == 32
    # Functional sanity check.
    svc.handle_index({"documents": [{"id": "1", "content": "hello world"}]})
    res = svc.handle_search({"query": "hello"})
    assert res["total"] >= 1


def test_build_service_accepts_injected_backend_and_embedder():
    cfg = SearchConfig(embedder_dim=16)
    backend = InMemorySearchBackend(cfg)
    from brain_search import HashingEmbedder

    svc = build_service(cfg, backend=backend, embedder=HashingEmbedder(dim=16))
    assert svc.index.backend is backend


def test_build_service_qdrant_kind_without_url_raises():
    # qdrant-client is installed in this environment, but no url/client is
    # configured, so construction must fail with a clear error.
    from brain_search.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError):
        build_service(SearchConfig(embedder_dim=16, qdrant_url=None), backend_kind="qdrant")
