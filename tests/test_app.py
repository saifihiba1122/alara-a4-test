"""Tests for the optional FastAPI HTTP layer.

Skipped when FastAPI is not installed.  Uses FastAPI's TestClient to exercise
the endpoints end-to-end through the service layer.
"""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

# Starlette/FastAPI still use asyncio.iscoroutinefunction, which is deprecated
# in Python 3.14.  That is a third-party concern unrelated to this module, so
# silence it inside the HTTP-layer tests.
pytestmark = pytest.mark.filterwarnings(
    "ignore:.*asyncio.iscoroutinefunction.*:DeprecationWarning"
)

from brain_search import SearchConfig, build_service  # noqa: E402
from brain_search.app import create_app  # noqa: E402


@pytest.fixture()
def client():
    app = create_app(build_service(SearchConfig(embedder_dim=128, default_page_size=5)))
    return TestClient(app)


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_index_then_search_round_trip(client):
    res = client.post(
        "/documents",
        json={"documents": [
            {
                "id": "1",
                "content": "the brain stores episodic memory",
                "metadata": {"source": "memory"},
            },
            {
                "id": "2",
                "content": "neural networks learn patterns",
                "metadata": {"source": "agent"},
            },
        ]},
    )
    assert res.status_code == 200
    assert res.json() == {"indexed": 2}

    res = client.post(
        "/search",
        json={"query": "episodic memory", "mode": "hybrid", "page_size": 5},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["hits"][0]["id"] == "1"
    assert "score" in body["hits"][0]
    assert body["page"] == 1


def test_search_pagination_in_response(client):
    client.post(
        "/documents",
        json={"documents": [{"id": str(i), "content": f"memory doc {i}"} for i in range(12)]},
    )
    res = client.post("/search", json={"query": "memory", "page": 1, "page_size": 5})
    body = res.json()
    assert body["page_size"] == 5
    assert len(body["hits"]) <= 5
    assert body["total"] >= 12


def test_stats_endpoint(client):
    client.post("/documents", json={"documents": [{"id": "x", "content": "hello memory"}]})
    res = client.get("/stats")
    assert res.status_code == 200
    assert res.json()["count"] >= 1


def test_delete_endpoint(client):
    client.post(
        "/documents",
        json={"documents": [{"id": "d1", "content": "deletable memory doc"}]},
    )
    res = client.request("DELETE", "/documents", json={"ids": ["d1"]})
    assert res.status_code == 200
    assert res.json() == {"deleted": 1}


def test_bad_search_returns_400(client):
    res = client.post("/search", json={"query": "x", "mode": "bogus"})
    assert res.status_code == 400
