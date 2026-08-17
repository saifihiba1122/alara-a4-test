"""Stateless request handlers for the search service.

:class:`SearchService` wraps a :class:`~brain_search.index.SearchIndex` and
exposes the operations an HTTP/RPC handler would call: indexing, deletion,
search, and stats.  Every method is stateless -- it operates only on its
arguments and the injected index -- so any number of service instances can run
behind a load balancer sharing the same backing index.

List-style responses are always paginated; the service never returns an
unbounded collection.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .config import SearchConfig
from .exceptions import QueryError
from .index import SearchIndex
from .models import IndexStats, SearchDocument, SearchHit, SearchPage, SearchQuery


class SearchService:
    """Stateless facade over a :class:`SearchIndex`."""

    def __init__(self, index: SearchIndex) -> None:
        self._index = index

    @property
    def index(self) -> SearchIndex:
        return self._index

    @property
    def config(self) -> SearchConfig:
        return self._index.config

    # ------------------------------------------------------------- write paths

    def handle_index(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Index a list of documents supplied as plain dicts.

        Expected ``payload`` shape::

            {"documents": [{"id": "...", "content": "...", "metadata": {...}}, ...]}
        """
        raw = payload.get("documents")
        if raw is None:
            raise QueryError("payload must contain a 'documents' list")
        if not isinstance(raw, list):
            raise QueryError("'documents' must be a list")
        documents = [_doc_from_dict(item) for item in raw]
        count = self._index.index(documents)
        return {"indexed": count}

    def handle_delete(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        raw = payload.get("ids")
        if raw is None:
            raise QueryError("payload must contain an 'ids' list")
        if not isinstance(raw, list):
            raise QueryError("'ids' must be a list")
        ids = [str(i) for i in raw]
        removed = self._index.remove(ids)
        return {"deleted": removed}

    # ------------------------------------------------------------- read paths

    def handle_search(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run a paginated search.

        Expected ``payload`` shape::

            {
              "query": "how does memory work",
              "mode": "hybrid",            # optional
              "top_k": 50,                 # optional, capped by config
              "page": 1,                   # optional
              "page_size": 20,             # optional, capped by config
              "filters": {"source": "memory"},  # optional
              "min_score": 0.0,            # optional
            }
        """
        query = _query_from_dict(payload, self.config)
        ranked = self._index.search(query)

        # Fetch the matched documents in a single batch (no N+1).
        ids = [doc_id for doc_id, _ in ranked]
        documents = self._index.fetch(ids) if ids else {}

        # Preserve the ranked order; drop any id that vanished between the
        # ranking and the fetch (e.g. concurrently deleted).
        hits = [
            SearchHit(document=documents[doc_id], score=score)
            for doc_id, score in ranked
            if doc_id in documents
        ]

        page, page_size = self.config.paginate(query.page, query.page_size)
        total = len(hits)
        start = (page - 1) * page_size
        end = start + page_size
        page_hits = hits[start:end]
        result = SearchPage(
            hits=page_hits, page=page, page_size=page_size, total=total
        )
        return result.as_dict()

    def handle_stats(self) -> dict[str, Any]:
        stats: IndexStats = self._index.stats()
        return stats.as_dict()


# --------------------------------------------------------------------- helpers


def _doc_from_dict(item: Any) -> SearchDocument:
    if not isinstance(item, Mapping):
        raise QueryError("each document must be a mapping")
    doc_id = item.get("id")
    content = item.get("content")
    if not doc_id or not isinstance(doc_id, str):
        raise QueryError("document 'id' must be a non-empty string")
    if content is None or not isinstance(content, str):
        raise QueryError(f"document {doc_id!r} must have string 'content'")
    metadata = item.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        raise QueryError(f"document {doc_id!r} 'metadata' must be a mapping")
    vector = item.get("vector")
    return SearchDocument(
        id=doc_id,
        content=content,
        metadata=dict(metadata),
        vector=list(vector) if vector is not None else None,
    )


def _query_from_dict(payload: Mapping[str, Any], config: SearchConfig) -> SearchQuery:
    if not isinstance(payload, Mapping):
        raise QueryError("payload must be a mapping")
    query_text = payload.get("query", "")
    mode = payload.get("mode", "hybrid")
    filters = payload.get("filters") or {}
    if not isinstance(filters, Mapping):
        raise QueryError("'filters' must be a mapping")
    vector = payload.get("vector")
    return SearchQuery(
        query=query_text,
        mode=mode,
        top_k=payload.get("top_k"),
        page=payload.get("page"),
        page_size=payload.get("page_size"),
        filters=dict(filters),
        min_score=payload.get("min_score"),
        vector=list(vector) if vector is not None else None,
    )


__all__ = ["SearchService"]
