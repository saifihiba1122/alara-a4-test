"""Data models for the brain search module.

These plain dataclasses are the serialisable contract between the search
service and its callers.  They deliberately contain no behaviour that depends
on a backend, so they can be JSON-encoded and shipped across a process or
network boundary without pulling in heavy dependencies.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .exceptions import QueryError

FilterValue = str | int | float | bool


@dataclass(frozen=True)
class SearchDocument:
    """A single document stored in the search index.

    Attributes
    ----------
    id:
        Stable, unique identifier.  Re-indexing the same id replaces the
        prior document.
    content:
        The natural-language text that will be tokenised and embedded.
    metadata:
        Arbitrary key/value attributes used for filtering (e.g.
        ``{"source": "memory", "agent_id": "a1"}``).
    vector:
        Optional pre-computed embedding.  When omitted the index computes one
        from ``content`` using the configured embedder.
    created_at, updated_at:
        POSIX timestamps (seconds).  Defaults to the construction time.
    """

    id: str
    content: str
    metadata: Mapping[str, FilterValue] = field(default_factory=dict)
    vector: Sequence[float] | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or self.id == "":
            raise ValueError("SearchDocument.id must be a non-empty string")
        if not isinstance(self.content, str):
            raise ValueError("SearchDocument.content must be a string")
        # Metadata values must be JSON-friendly scalars so they can be used
        # as filter predicates and serialised without surprises.
        for key, value in self.metadata.items():
            if not isinstance(key, str):
                raise ValueError("metadata keys must be strings")
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError(
                    f"metadata value for {key!r} must be str/int/float/bool, "
                    f"got {type(value).__name__}"
                )

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class SearchQuery:
    """A request to retrieve documents from the index.

    ``mode`` selects the retrieval strategy:

    * ``"semantic"``  - dense vector similarity only.
    * ``"keyword"``   - BM25 lexical matching only.
    * ``"hybrid"``    - Reciprocal Rank Fusion of semantic + keyword rankings.

    ``filters`` is a mapping of metadata field to either a scalar (equality)
    or a small operator dict (``{"$gte": 5}``, ``{"$in": [...]}``, ...).
    """

    query: str
    mode: str = "hybrid"
    top_k: int | None = None
    page: int | None = None
    page_size: int | None = None
    filters: Mapping[str, Any] = field(default_factory=dict)
    min_score: float | None = None
    vector: Sequence[float] | None = None

    VALID_MODES = frozenset({"semantic", "keyword", "hybrid"})

    def __post_init__(self) -> None:
        if not isinstance(self.query, str):
            raise QueryError("query must be a string")
        if self.mode not in self.VALID_MODES:
            raise QueryError(
                f"mode must be one of {sorted(self.VALID_MODES)}, got {self.mode!r}"
            )
        if self.query.strip() == "" and self.vector is None:
            raise QueryError("query text is required when no explicit vector is given")

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "top_k": self.top_k,
            "page": self.page,
            "page_size": self.page_size,
            "filters": dict(self.filters),
            "min_score": self.min_score,
        }


@dataclass(frozen=True)
class SearchHit:
    """A single result row: a document plus its relevance score."""

    document: SearchDocument
    score: float

    def as_dict(self) -> dict[str, Any]:
        payload = self.document.as_dict()
        payload["score"] = self.score
        return payload


@dataclass(frozen=True)
class SearchPage:
    """A paginated slice of search results."""

    hits: Sequence[SearchHit]
    page: int
    page_size: int
    total: int

    @property
    def total_pages(self) -> int:
        if self.page_size <= 0:
            return 0
        return (self.total + self.page_size - 1) // self.page_size

    @property
    def has_next(self) -> bool:
        return self.page < self.total_pages

    def as_dict(self) -> dict[str, Any]:
        return {
            "hits": [h.as_dict() for h in self.hits],
            "page": self.page,
            "page_size": self.page_size,
            "total": self.total,
            "total_pages": self.total_pages,
        }


@dataclass(frozen=True)
class IndexStats:
    """Summary statistics about the index."""

    count: int
    dim: int
    last_updated: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "dim": self.dim,
            "last_updated": self.last_updated,
        }


__all__ = [
    "SearchDocument",
    "SearchQuery",
    "SearchHit",
    "SearchPage",
    "IndexStats",
    "FilterValue",
]
