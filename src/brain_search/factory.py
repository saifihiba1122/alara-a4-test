"""Construction helpers for the search service.

Centralising object creation here keeps wiring in one place and makes it easy
to swap the backend (in-memory for tests, Qdrant for production) via a single
``backend`` argument or environment variable.
"""

from __future__ import annotations

from typing import Literal

from .backend import InMemorySearchBackend, SearchBackend
from .config import SearchConfig
from .embeddings import Embedder, HashingEmbedder
from .index import SearchIndex
from .service import SearchService


def build_backend(
    config: SearchConfig | None = None,
    *,
    kind: Literal["memory", "qdrant"] = "memory",
) -> SearchBackend:
    """Construct a backend by kind.

    ``kind="qdrant"`` requires ``qdrant-client`` and a configured
    ``qdrant_url``; otherwise falls back to the in-memory backend.
    """
    cfg = config or SearchConfig()
    if kind == "qdrant":
        from .qdrant_backend import QdrantSearchBackend

        return QdrantSearchBackend(cfg)
    if kind == "memory":
        return InMemorySearchBackend(cfg)
    raise ValueError(f"unknown backend kind {kind!r}")


def build_service(
    config: SearchConfig | None = None,
    *,
    backend: SearchBackend | None = None,
    embedder: Embedder | None = None,
    backend_kind: Literal["memory", "qdrant"] = "memory",
) -> SearchService:
    """Build a fully wired :class:`SearchService`."""
    cfg = config or SearchConfig()
    be = backend or build_backend(cfg, kind=backend_kind)
    emb = embedder or HashingEmbedder(dim=cfg.embedder_dim)
    index = SearchIndex(be, embedder=emb, config=cfg)
    return SearchService(index)


__all__ = ["build_backend", "build_service"]
