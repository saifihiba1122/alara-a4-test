"""Tests for data model validation."""

from __future__ import annotations

import pytest

from brain_search.models import SearchDocument, SearchPage, SearchQuery

# ----------------------------------------------------------- SearchDocument --


def test_document_requires_non_empty_id():
    with pytest.raises(ValueError):
        SearchDocument(id="", content="x")


def test_document_requires_string_content():
    with pytest.raises(ValueError):
        SearchDocument(id="1", content=123)  # type: ignore[arg-type]


def test_document_rejects_non_scalar_metadata():
    with pytest.raises(ValueError):
        SearchDocument(id="1", content="x", metadata={"bad": [1, 2, 3]})


def test_document_accepts_scalar_metadata():
    doc = SearchDocument(
        id="1", content="x", metadata={"a": "s", "b": 1, "c": 1.5, "d": True}
    )
    assert doc.metadata["a"] == "s"
    assert doc.metadata["b"] == 1


def test_document_as_dict_excludes_vector():
    doc = SearchDocument(id="1", content="hello", metadata={"k": "v"})
    payload = doc.as_dict()
    assert "vector" not in payload
    assert payload["id"] == "1"
    assert payload["content"] == "hello"


# -------------------------------------------------------------- SearchQuery --


def test_query_validates_mode():
    from brain_search.exceptions import QueryError

    with pytest.raises(QueryError):
        SearchQuery(query="x", mode="nonsense")


def test_query_requires_text_when_no_vector():
    from brain_search.exceptions import QueryError

    with pytest.raises(QueryError):
        SearchQuery(query="   ", mode="hybrid")


def test_query_accepts_explicit_vector_without_text():
    q = SearchQuery(query="", mode="semantic", vector=[0.1] * 8)
    assert q.vector is not None


# --------------------------------------------------------------- SearchPage --


def test_search_page_pagination_properties():
    page = SearchPage(hits=[], page=2, page_size=10, total=25)
    assert page.total_pages == 3
    assert page.has_next is True


def test_search_page_no_next_on_last_page():
    page = SearchPage(hits=[], page=3, page_size=10, total=25)
    assert page.has_next is False


def test_search_page_as_dict_shape():
    page = SearchPage(hits=[], page=1, page_size=5, total=0)
    d = page.as_dict()
    assert d["page"] == 1
    assert d["total_pages"] == 0
    assert d["hits"] == []
