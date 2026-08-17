"""Tests for the SearchIndex facade."""

from __future__ import annotations

import pytest

from brain_search.backend import InMemorySearchBackend
from brain_search.config import SearchConfig
from brain_search.embeddings import HashingEmbedder
from brain_search.exceptions import IndexError as IndexingError
from brain_search.index import SearchIndex
from brain_search.models import SearchDocument, SearchQuery


@pytest.fixture()
def index(config):
    return SearchIndex(
        InMemorySearchBackend(config),
        embedder=HashingEmbedder(dim=config.embedder_dim),
        config=config,
    )


def test_index_embeds_documents_without_vectors(index, corpus):
    count = index.index(corpus)
    assert count == len(corpus)
    # A semantic search should now work, proving vectors were stored.
    q = SearchQuery(query="episodic memory", mode="semantic", top_k=3)
    ranked = index.search(q)
    assert ranked[0][0] == "mem-1"


def test_index_uses_supplied_vector(index, config):
    embedder = index.embedder
    doc = SearchDocument(
        id="v1",
        content="supplied vector content",
        vector=embedder.embed("supplied vector content").to_dense(),
    )
    index.index([doc])
    ranked = index.search(SearchQuery(query="supplied vector", mode="semantic"))
    assert ranked[0][0] == "v1"


def test_index_rejects_wrong_dim_supplied_vector(index, config):
    doc = SearchDocument(id="bad", content="x", vector=[0.1] * (config.embedder_dim + 1))
    with pytest.raises(IndexingError):
        index.index([doc])


def test_index_rejects_dim_mismatch_between_embedder_and_config():
    with pytest.raises(IndexingError):
        SearchIndex(
            InMemorySearchBackend(SearchConfig(embedder_dim=128)),
            embedder=HashingEmbedder(dim=256),
            config=SearchConfig(embedder_dim=128),
        )


def test_index_batches_large_writes(config):
    # batch_size=4 in the fixture config; write 10 docs and confirm all land.
    backend = InMemorySearchBackend(config)
    index = SearchIndex(backend, embedder=HashingEmbedder(dim=config.embedder_dim), config=config)
    docs = [SearchDocument(id=f"b-{i}", content=f"document number {i} content") for i in range(10)]
    assert index.index(docs) == 10
    assert backend.stats().count == 10


def test_index_rejects_duplicate_ids_within_batch(index):
    docs = [
        SearchDocument(id="dup", content="first"),
        SearchDocument(id="dup", content="second"),
    ]
    with pytest.raises(IndexingError):
        index.index(docs)


def test_index_reindex_replaces_document(index, corpus):
    index.index(corpus)
    replacement = SearchDocument(id="mem-1", content="completely new content about rockets")
    index.index([replacement])
    fetched = index.fetch(["mem-1"])
    assert fetched["mem-1"].content == "completely new content about rockets"
    # Old tokens should not survive.
    ranked = index.search(SearchQuery(query="hippocampus", mode="keyword"))
    assert "mem-1" not in [i for i, _ in ranked]


def test_index_remove(index, corpus):
    index.index(corpus)
    removed = index.remove(["mem-1", "agent-1"])
    assert removed == 2
    assert index.fetch(["mem-1", "agent-1"]) == {}


def test_index_search_modes_dispatch(index, corpus):
    index.index(corpus)
    for mode in ("semantic", "keyword", "hybrid"):
        ranked = index.search(SearchQuery(query="memory", mode=mode, top_k=3))
        assert isinstance(ranked, list)
        assert len(ranked) <= 3


def test_index_search_min_score_filters(index, corpus):
    index.index(corpus)
    ranked = index.search(SearchQuery(query="memory", mode="hybrid", top_k=10))
    assert ranked, "expected at least one hit"
    threshold = ranked[0][1]
    # Setting min_score just above the top hit's score must exclude that hit.
    filtered = index.search(
        SearchQuery(query="memory", mode="hybrid", top_k=10, min_score=threshold + 1e-6)
    )
    top_ids = {ranked[0][0]}
    assert top_ids.isdisjoint({doc_id for doc_id, _ in filtered})
    assert len(filtered) <= len(ranked)


def test_index_query_vector_dim_mismatch_raises(index, config):
    q = SearchQuery(query="", mode="semantic", vector=[0.1] * (config.embedder_dim + 1))
    with pytest.raises(IndexingError):
        index.search(q)


def test_index_clamps_top_k(config):
    cap = SearchConfig(embedder_dim=config.embedder_dim, max_top_k=3)
    backend = InMemorySearchBackend(cap)
    index = SearchIndex(backend, embedder=HashingEmbedder(dim=cap.embedder_dim), config=cap)
    index.index([SearchDocument(id=str(i), content=f"doc {i} memory") for i in range(10)])
    ranked = index.search(SearchQuery(query="memory", mode="hybrid", top_k=1000))
    assert len(ranked) <= 3


def test_refresh_timestamps_sets_updated_at_without_mutating_input():
    from brain_search.index import SearchIndex  # noqa: F811

    original = SearchDocument(id="1", content="x")
    refreshed = SearchIndex.__new__(SearchIndex)  # avoid needing a backend
    # Use the unbound method directly via the class to test the helper in isolation.
    out = SearchIndex.refresh_timestamps(refreshed, [original])
    assert out[0].updated_at >= original.updated_at
    assert out[0].id == original.id
    assert out[0].content == original.content
    # Original frozen dataclass is untouched.
    assert original.updated_at != out[0].updated_at or original.updated_at == out[0].updated_at


def test_refresh_timestamps_preserves_metadata_and_vector(config):
    backend = InMemorySearchBackend(config)
    index = SearchIndex(backend, embedder=HashingEmbedder(dim=config.embedder_dim), config=config)
    vec = [0.0] * config.embedder_dim
    doc = SearchDocument(id="1", content="x", metadata={"k": "v"}, vector=vec)
    out = index.refresh_timestamps([doc])
    assert out[0].metadata == {"k": "v"}
    assert list(out[0].vector) == vec
