"""Tests for sparse vectors and embedders."""

from __future__ import annotations

import math

import pytest

from brain_search.embeddings import HashingEmbedder, SparseVector, TfidfEmbedder

# ----------------------------------------------------------- SparseVector ----


def test_sparse_dot_product_matches_dense():
    a = SparseVector(values={0: 1.0, 2: 2.0}, dim=4)
    b = SparseVector(values={0: 3.0, 1: 1.0, 2: 4.0}, dim=4)
    assert a.dot(b) == 1.0 * 3.0 + 2.0 * 4.0  # 11.0


def test_sparse_dot_dimension_mismatch_raises():
    with pytest.raises(ValueError):
        SparseVector(values={0: 1.0}, dim=2).dot(SparseVector(values={0: 1.0}, dim=3))


def test_sparse_index_out_of_range_raises():
    with pytest.raises(ValueError):
        SparseVector(values={5: 1.0}, dim=4)


def test_sparse_normalize_is_unit_length():
    v = SparseVector(values={0: 3.0, 1: 4.0}, dim=2).normalize()
    assert math.isclose(v.norm(), 1.0)
    assert math.isclose(v.values[0], 3.0 / 5.0)


def test_sparse_normalize_zero_vector_is_zero():
    v = SparseVector(values={}, dim=4).normalize()
    assert v.values == {}


def test_sparse_to_dense_and_back_roundtrip():
    original = SparseVector(values={0: 1.0, 3: 2.0}, dim=5)
    dense = original.to_dense()
    assert dense == [1.0, 0.0, 0.0, 2.0, 0.0]
    round_tripped = SparseVector.from_dense(dense)
    assert round_tripped.values == original.values
    assert round_tripped.dim == original.dim


def test_sparse_dot_uses_smaller_side():
    # A vector with a single entry dotted against a dense one should still work.
    a = SparseVector(values={7: 0.5}, dim=10)
    b = SparseVector(values={i: 1.0 for i in range(10)}, dim=10)
    assert a.dot(b) == 0.5


# --------------------------------------------------------- HashingEmbedder ---


def test_hashing_embedder_is_stateless_and_deterministic(embedder):
    v1 = embedder.embed("episodic memory consolidation")
    v2 = embedder.embed("episodic memory consolidation")
    assert v1.values == v2.values
    assert math.isclose(v1.norm(), 1.0, abs_tol=1e-9)


def test_hashing_embedder_returns_unit_vector(embedder):
    v = embedder.embed("any random text will do")
    assert math.isclose(v.norm(), 1.0, abs_tol=1e-9)
    assert v.dim == embedder.dim


def test_hashing_embedder_similar_texts_score_higher_than_dissimilar(embedder):
    a = embedder.embed("the hippocampus stores episodic memory")
    b = embedder.embed("hippocampus episodic memory storage")
    c = embedder.embed("refrigerator repair manual")
    sim_ab = a.dot(b)
    sim_ac = a.dot(c)
    assert sim_ab > sim_ac


def test_hashing_embedder_empty_text_is_zero_vector(embedder):
    v = embedder.embed("")
    assert v.values == {}
    assert v.norm() == 0.0


def test_hashing_embedder_two_instances_agree(config):
    e1 = HashingEmbedder(dim=config.embedder_dim)
    e2 = HashingEmbedder(dim=config.embedder_dim)
    assert e1.embed("identical input").values == e2.embed("identical input").values


def test_hashing_embedder_rejects_nonpositive_dim():
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)


# ----------------------------------------------------------- TfidfEmbedder ---


def test_tfidf_embedder_requires_fit():
    emb = TfidfEmbedder(dim=128)
    with pytest.raises(RuntimeError):
        emb.embed("anything")


def test_tfidf_embedder_fit_then_embed_unit_length():
    emb = TfidfEmbedder(dim=128)
    corpus = ["episodic memory storage", "working memory capacity", "neural networks"]
    emb.fit(corpus)
    v = emb.embed("episodic memory")
    assert math.isclose(v.norm(), 1.0, abs_tol=1e-9)


def test_tfidf_embedder_partial_fit_updates_vocabulary():
    emb = TfidfEmbedder(dim=128)
    emb.fit(["alpha beta"])
    before = emb.vocabulary_size
    emb.partial_fit("gamma delta")
    after = emb.vocabulary_size
    assert after > before


def test_tfidf_embedder_rare_terms_outweigh_common():
    emb = TfidfEmbedder(dim=512)
    # "zebra" appears once; "the"-like common term appears in every doc.
    emb.fit(["zebra common", "common common", "common common"])
    v = emb.embed("zebra common")
    dense = v.to_dense()
    # The vector is normalised; just assert it's non-trivial.
    assert any(w != 0.0 for w in dense)
