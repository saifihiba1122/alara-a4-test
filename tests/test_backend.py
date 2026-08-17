"""Tests for the in-memory search backend."""

from __future__ import annotations

import threading

import pytest

from brain_search.backend import InMemorySearchBackend, _rrf_fuse
from brain_search.embeddings import SparseVector
from brain_search.exceptions import BackendError, DocumentNotFoundError
from brain_search.models import SearchDocument


@pytest.fixture()
def backend(config):
    return InMemorySearchBackend(config)


@pytest.fixture()
def populated(backend, embedder, corpus):
    backend.upsert(corpus)
    vectors = {d.id: embedder.embed(d.content) for d in corpus}
    backend.store_vectors(vectors)
    return backend


# ------------------------------------------------------------- write paths --


def test_upsert_returns_count_and_stores(backend, corpus):
    assert backend.upsert(corpus) == len(corpus)
    fetched = backend.get([d.id for d in corpus])
    assert set(fetched) == {d.id for d in corpus}


def test_upsert_replaces_existing_document(backend):
    d1 = SearchDocument(id="1", content="alpha beta")
    d2 = SearchDocument(id="1", content="gamma delta")
    backend.upsert([d1])
    backend.upsert([d2])
    fetched = backend.get(["1"])
    assert fetched["1"].content == "gamma delta"
    # The old posting list must not leak tokens from the prior content.
    ranked = backend.search_keyword(["alpha"], top_k=10)
    assert ranked == []


def test_delete_removes_document_and_postings(backend, corpus):
    backend.upsert(corpus)
    removed = backend.delete(["mem-1"])
    assert removed == 1
    assert "mem-1" not in backend.get(["mem-1"])
    # Tokens of the deleted doc should no longer match.
    assert backend.search_keyword(["hippocampus"], top_k=10) == []


def test_delete_missing_id_returns_zero(backend):
    assert backend.delete(["nope"]) == 0


def test_store_vectors_requires_existing_document(backend):
    vec = SparseVector(values={0: 1.0}, dim=backend.config.embedder_dim).normalize()
    with pytest.raises(DocumentNotFoundError):
        backend.store_vectors({"ghost": vec})


def test_store_vectors_rejects_dimension_mismatch(backend, corpus):
    backend.upsert(corpus[:1])
    bad = SparseVector(values={0: 1.0}, dim=backend.config.embedder_dim + 1)
    with pytest.raises(BackendError):
        backend.store_vectors({corpus[0].id: bad})


# ------------------------------------------------------------- read paths --


def test_semantic_search_ranks_relevant_first(populated, embedder, corpus):
    qv = embedder.embed("episodic memory sleep")
    ranked = populated.search_semantic(qv, top_k=5)
    assert ranked[0][0] == "mem-1"


def test_semantic_search_respects_filters(populated, embedder):
    qv = embedder.embed("memory")
    ranked = populated.search_semantic(qv, top_k=10, filters={"source": "agent"})
    assert ranked  # non-empty
    for doc_id, _ in ranked:
        assert populated.get([doc_id])[doc_id].metadata["source"] == "agent"


def test_keyword_search_bm25_ranks_relevant(populated):
    ranked = populated.search_keyword(["reinforcement", "rewards"], top_k=5)
    assert ranked[0][0] == "agent-2"


def test_keyword_search_with_no_matching_tokens_returns_empty(populated):
    assert populated.search_keyword(["zzzznonexistent"], top_k=5) == []


def test_keyword_search_top_k_zero_returns_empty(populated):
    assert populated.search_keyword(["memory"], top_k=0) == []


def test_hybrid_combines_both_channels(populated, embedder):
    qv = embedder.embed("memory reward agent")
    ranked = populated.search_hybrid(qv, ["memory", "reward", "agent"], top_k=5)
    ids = [doc_id for doc_id, _ in ranked]
    assert len(ids) == len(set(ids))  # de-duplicated
    assert len(ranked) <= 5


def test_hybrid_respects_filters(populated, embedder):
    qv = embedder.embed("memory")
    ranked = populated.search_hybrid(
        qv, ["memory"], top_k=10, filters={"source": "memory"}
    )
    for doc_id, _ in ranked:
        assert populated.get([doc_id])[doc_id].metadata["source"] == "memory"


def test_stats_reports_count_and_dim(populated, config):
    stats = populated.stats()
    assert stats.count == 5
    assert stats.dim == config.embedder_dim


def test_rrf_fusion_orders_by_fused_score():
    semantic = [("a", 0.9), ("b", 0.8), ("c", 0.7)]
    keyword = [("b", 5.0), ("a", 4.0), ("d", 1.0)]
    fused = _rrf_fuse(semantic, keyword, k=60, semantic_weight=0.5)
    ids = [doc_id for doc_id, _ in fused]
    # "a" and "b" appear in both lists at high ranks -> should beat c and d.
    assert ids[:2] == ["a", "b"]
    assert "d" in ids


def test_rrf_fusion_weighting_bias():
    semantic = [("a", 0.9)]
    keyword = [("b", 0.9)]
    fused = _rrf_fuse(semantic, keyword, k=60, semantic_weight=0.9)
    # With heavy semantic weight, "a" should rank above "b".
    assert fused[0][0] == "a"


# ----------------------------------------------------------- thread safety --


def test_concurrent_upsert_and_search_are_safe(backend, embedder):
    errors: list[Exception] = []

    def writer(start: int) -> None:
        try:
            docs = [
                SearchDocument(id=f"w-{start}-{i}", content=f"doc number {i} alpha")
                for i in range(20)
            ]
            backend.upsert(docs)
            backend.store_vectors({d.id: embedder.embed(d.content) for d in docs})
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(50):
                backend.search_keyword(["alpha"], top_k=5)
                backend.stats()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(s,)) for s in range(4)]
    threads += [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert backend.stats().count == 80
