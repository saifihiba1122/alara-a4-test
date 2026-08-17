"""Tests for metadata filter evaluation."""

from __future__ import annotations

import pytest

from brain_search.exceptions import QueryError
from brain_search.filters import matches


def test_empty_predicate_matches_everything():
    assert matches({"a": 1}, {}) is True


def test_equality_match_and_miss():
    assert matches({"source": "memory"}, {"source": "memory"}) is True
    assert matches({"source": "memory"}, {"source": "agent"}) is False


def test_missing_field_is_not_equal():
    assert matches({"source": "memory"}, {"missing": "x"}) is False


def test_ne_operator():
    assert matches({"source": "memory"}, {"source": {"$ne": "agent"}}) is True
    assert matches({"source": "agent"}, {"source": {"$ne": "agent"}}) is False


def test_numeric_comparators():
    meta = {"score": 0.7}
    assert matches(meta, {"score": {"$gte": 0.5}}) is True
    assert matches(meta, {"score": {"$gt": 0.7}}) is False
    assert matches(meta, {"score": {"$lte": 0.7}}) is True
    assert matches(meta, {"score": {"$lt": 0.5}}) is False


def test_in_operator():
    assert matches({"agent_id": "a2"}, {"agent_id": {"$in": ["a1", "a2"]}}) is True
    assert matches({"agent_id": "a3"}, {"agent_id": {"$in": ["a1", "a2"]}}) is False


def test_in_requires_list():
    with pytest.raises(QueryError):
        matches({"x": 1}, {"x": {"$in": "notalist"}})


def test_numeric_operator_on_string_raises():
    with pytest.raises(QueryError):
        matches({"x": "abc"}, {"x": {"$gte": 1}})


def test_multiple_clauses_are_anded():
    meta = {"source": "memory", "score": 0.8}
    assert matches(meta, {"source": "memory", "score": {"$gte": 0.5}}) is True
    assert matches(meta, {"source": "memory", "score": {"$lt": 0.5}}) is False


def test_unknown_operator_raises():
    with pytest.raises(QueryError):
        matches({"x": 1}, {"x": {"$weird": 1}})
