"""Tests for the optional Qdrant backend.

Skipped entirely when ``qdrant-client`` is not installed, since the backend
cannot be constructed without it.  These tests verify the *client-agnostic*
logic (filter building, error paths) by injecting a fake client.
"""

from __future__ import annotations

import pytest

qdrant = pytest.importorskip("qdrant_client")
from brain_search.config import SearchConfig  # noqa: E402
from brain_search.exceptions import ConfigurationError  # noqa: E402
from brain_search.qdrant_backend import _HAS_QDRANT, QdrantSearchBackend  # noqa: E402


class FakePoint:
    def __init__(self, id, payload=None, score=0.0):
        self.id = id
        self.payload = payload
        self.score = score


class FakeCollectionInfo:
    def __init__(self, count=0):
        self.points_count = count
        self.last_update_time = None


class FakeClient:
    """Minimal fake of qdrant_client.QdrantClient for unit testing."""

    def __init__(self):
        self.collections = []
        self.upserts = []
        self.deletes = []
        self.scroll_return = ([], None)

    def get_collections(self):
        class C:
            def __init__(self, names):
                self.collections = [type("N", (), {"name": n})() for n in names]

        return C(self.collections)

    def create_collection(self, collection_name, vectors_config):
        self.collections.append(collection_name)

    def upsert(self, collection_name, points):
        self.upserts.append((collection_name, points))
        return None

    def delete(self, collection_name, points_selector):
        self.deletes.append((collection_name, points_selector))
        return None

    def retrieve(self, collection_name, ids, with_payload, with_vectors):
        return []

    def search(self, collection_name, query_vector, limit, query_filter):
        return []

    def scroll(self, collection_name, scroll_filter, limit):
        return self.scroll_return

    def get_collection(self, collection_name):
        return FakeCollectionInfo(count=0)


def test_has_qdrant_flag_matches_importorskip():
    assert _HAS_QDRANT is True


def test_qdrant_backend_requires_url_or_client():
    with pytest.raises(ConfigurationError):
        QdrantSearchBackend(SearchConfig(qdrant_url=None))


def test_qdrant_backend_creates_collection_when_absent():
    cfg = SearchConfig(embedder_dim=8, collection="test-brain")
    client = FakeClient()
    QdrantSearchBackend(cfg, client=client)
    assert "test-brain" in client.collections


def test_qdrant_upsert_sends_points():
    from brain_search.models import SearchDocument

    cfg = SearchConfig(embedder_dim=4, collection="c")
    client = FakeClient()
    backend = QdrantSearchBackend(cfg, client=client)
    doc = SearchDocument(id="1", content="hi", metadata={"k": "v"}, vector=[0.1, 0.2, 0.3, 0.4])
    backend.upsert([doc])
    assert len(client.upserts) == 1
    _, points = client.upserts[0]
    assert points[0].id == "1"


def test_qdrant_upsert_rejects_missing_vector():
    from brain_search.exceptions import BackendError
    from brain_search.models import SearchDocument

    cfg = SearchConfig(embedder_dim=4, collection="c")
    backend = QdrantSearchBackend(cfg, client=FakeClient())
    with pytest.raises(BackendError):
        backend.upsert([SearchDocument(id="1", content="hi")])


def test_qdrant_delete_sends_selector():
    cfg = SearchConfig(embedder_dim=4, collection="c")
    client = FakeClient()
    backend = QdrantSearchBackend(cfg, client=client)
    assert backend.delete(["a", "b"]) == 2
    assert client.deletes


def test_qdrant_store_vectors_is_noop():
    cfg = SearchConfig(embedder_dim=4, collection="c")
    backend = QdrantSearchBackend(cfg, client=FakeClient())
    # Should not raise; returns None.
    assert backend.store_vectors({}) is None


# --------------------------------------------------- filter building ---------


def test_build_filter_none_when_empty():
    cfg = SearchConfig(embedder_dim=4, collection="c")
    backend = QdrantSearchBackend(cfg, client=FakeClient())
    assert backend._build_filter(None) is None
    assert backend._build_filter({}) is None


def test_build_filter_equality_clause():
    cfg = SearchConfig(embedder_dim=4, collection="c")
    backend = QdrantSearchBackend(cfg, client=FakeClient())
    flt = backend._build_filter({"source": "memory"})
    assert flt is not None
    assert len(flt.must) == 1


def test_build_filter_operators():
    cfg = SearchConfig(embedder_dim=4, collection="c")
    backend = QdrantSearchBackend(cfg, client=FakeClient())
    flt = backend._build_filter(
        {"score": {"$gte": 0.5}, "tag": {"$in": ["a", "b"]}, "src": {"$ne": "x"}}
    )
    assert flt is not None
    assert len(flt.must) >= 2  # $ne contributes a must_not filter


def test_build_filter_unknown_operator_raises():
    from brain_search.exceptions import BackendError

    cfg = SearchConfig(embedder_dim=4, collection="c")
    backend = QdrantSearchBackend(cfg, client=FakeClient())
    with pytest.raises(BackendError):
        backend._build_filter({"x": {"$bogus": 1}})


# --------------------------------------------------- search / get / stats ----


class RichFakeClient(FakeClient):
    """Fake client that returns canned results for read paths."""

    def __init__(self):
        super().__init__()
        self.search_results = [
            FakePoint("1", {"content": "hit", "metadata": {"source": "memory"}}, 0.9)
        ]
        self.retrieve_results = [
            FakePoint(
                "1",
                {
                    "content": "hit",
                    "metadata": {"source": "memory"},
                    "created_at": 1.0,
                    "updated_at": 2.0,
                },
            )
        ]
        self.collection_info = FakeCollectionInfo(count=7)

    def search(self, collection_name, query_vector, limit, query_filter):
        return self.search_results

    def retrieve(self, collection_name, ids, with_payload, with_vectors):
        return self.retrieve_results

    def get_collection(self, collection_name):
        return self.collection_info


def test_search_semantic_returns_scored_pairs():
    cfg = SearchConfig(embedder_dim=4, collection="c")
    from brain_search.embeddings import SparseVector

    backend = QdrantSearchBackend(cfg, client=RichFakeClient())
    qv = SparseVector(values={0: 1.0}, dim=4).normalize()
    ranked = backend.search_semantic(qv, top_k=5)
    assert ranked == [("1", 0.9)]


def test_get_returns_searchdocument_objects():
    cfg = SearchConfig(embedder_dim=4, collection="c")
    backend = QdrantSearchBackend(cfg, client=RichFakeClient())
    fetched = backend.get(["1"])
    assert "1" in fetched
    assert fetched["1"].content == "hit"
    assert fetched["1"].metadata["source"] == "memory"


def test_stats_reports_count():
    cfg = SearchConfig(embedder_dim=4, collection="c")
    backend = QdrantSearchBackend(cfg, client=RichFakeClient())
    stats = backend.stats()
    assert stats.count == 7


def test_search_keyword_with_overlapping_content():
    cfg = SearchConfig(embedder_dim=4, collection="c")
    client = RichFakeClient()
    # scroll returns a point whose content overlaps the query tokens.
    client.scroll_return = (
        [FakePoint("1", {"content": "episodic memory storage"})],
        None,
    )
    backend = QdrantSearchBackend(cfg, client=client)
    ranked = backend.search_keyword(["episodic", "memory"], top_k=5)
    assert ranked
    assert ranked[0][0] == "1"


def test_search_hybrid_delegates_to_both_channels():
    cfg = SearchConfig(embedder_dim=4, collection="c")
    client = RichFakeClient()
    client.scroll_return = (
        [FakePoint("1", {"content": "episodic memory"})],
        None,
    )
    backend = QdrantSearchBackend(cfg, client=client)
    from brain_search.embeddings import SparseVector

    qv = SparseVector(values={0: 1.0}, dim=4).normalize()
    ranked = backend.search_hybrid(qv, ["episodic", "memory"], top_k=5)
    assert ranked[0][0] == "1"


def test_search_semantic_top_k_zero_returns_empty():
    cfg = SearchConfig(embedder_dim=4, collection="c")
    backend = QdrantSearchBackend(cfg, client=RichFakeClient())
    from brain_search.embeddings import SparseVector

    qv = SparseVector(values={0: 1.0}, dim=4).normalize()
    assert backend.search_semantic(qv, top_k=0) == []


def test_vector_payload_rejects_dim_mismatch():
    from brain_search.exceptions import BackendError
    from brain_search.models import SearchDocument

    cfg = SearchConfig(embedder_dim=4, collection="c")
    backend = QdrantSearchBackend(cfg, client=FakeClient())
    doc = SearchDocument(id="1", content="x", vector=[0.1, 0.2])
    with pytest.raises(BackendError):
        backend.upsert([doc])
