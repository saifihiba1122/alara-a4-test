"""brain_search: search functionality for the brain repository.

A self-contained, horizontally-scalable search module providing hybrid
(semantic + lexical) retrieval over an indexed document corpus.  The core is
pure Python with no third-party dependencies; production-scale backends
(Qdrant) and an HTTP layer (FastAPI) are optional.

Quick start
-----------
    from brain_search import build_service, SearchDocument, SearchQuery

    service = build_service()
    service.handle_index({"documents": [
        {
            "id": "1",
            "content": "The brain stores episodic memory",
            "metadata": {"source": "memory"},
        },
    ]})
    result = service.handle_search({"query": "episodic memory", "mode": "hybrid"})
"""

from __future__ import annotations

from .__about__ import __version__
from .backend import InMemorySearchBackend, SearchBackend
from .config import SearchConfig
from .embeddings import Embedder, HashingEmbedder, SparseVector, TfidfEmbedder
from .exceptions import (
    BackendError,
    ConfigurationError,
    DocumentNotFoundError,
    IndexError,
    QueryError,
    SearchError,
)
from .factory import build_backend, build_service
from .filters import matches as filter_matches
from .index import SearchIndex
from .models import FilterValue, IndexStats, SearchDocument, SearchHit, SearchPage, SearchQuery
from .pipeline import normalize, tokenize
from .service import SearchService

__all__ = [
    "__version__",
    # config
    "SearchConfig",
    # models
    "SearchDocument",
    "SearchQuery",
    "SearchHit",
    "SearchPage",
    "IndexStats",
    "FilterValue",
    # embeddings
    "Embedder",
    "HashingEmbedder",
    "TfidfEmbedder",
    "SparseVector",
    # backend
    "SearchBackend",
    "InMemorySearchBackend",
    # index / service
    "SearchIndex",
    "SearchService",
    # factory
    "build_backend",
    "build_service",
    # pipeline / filters
    "tokenize",
    "normalize",
    "filter_matches",
    # exceptions
    "SearchError",
    "BackendError",
    "ConfigurationError",
    "DocumentNotFoundError",
    "IndexError",
    "QueryError",
]
