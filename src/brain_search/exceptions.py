"""Exception hierarchy for the brain search module.

All errors raised by ``brain_search`` derive from :class:`SearchError` so that
callers can catch the module's failures with a single ``except`` clause while
still being able to discriminate between specific failure modes.
"""

from __future__ import annotations

from typing import Any


class SearchError(Exception):
    """Base class for every error raised by :mod:`brain_search`."""


class DocumentNotFoundError(SearchError):
    """Raised when a requested document id is not present in the index."""

    def __init__(self, document_id: Any) -> None:
        self.document_id = document_id
        super().__init__(f"Document not found: {document_id!r}")


class BackendError(SearchError):
    """Raised by a :class:`SearchBackend` when an operation fails."""


class IndexError(SearchError):  # noqa: A001 - intentional, module-scoped name
    """Raised when the index rejects an indexing request (validation, etc.)."""


class QueryError(SearchError):
    """Raised when a search query is malformed or violates constraints."""


class ConfigurationError(SearchError):
    """Raised when the module is misconfigured (missing optional dep, etc.)."""


__all__ = [
    "SearchError",
    "DocumentNotFoundError",
    "BackendError",
    "IndexError",
    "QueryError",
    "ConfigurationError",
]
