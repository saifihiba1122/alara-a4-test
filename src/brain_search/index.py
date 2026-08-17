"""The :class:`SearchIndex` facade.

``SearchIndex`` composes an :class:`~brain_search.embeddings.Embedder` with a
:class:`~brain_search.backend.SearchBackend` and exposes a small, high-level
API: index documents, remove them, and run queries.  It is responsible for:

* Embedding documents that arrive without a pre-computed vector.
* Batching writes so a single ``index`` call never sends an unbounded payload
  to the backend (and never does O(n) individual round-trips -- i.e. no N+1).
* Dispatching a :class:`~brain_search.models.SearchQuery` to the right backend
  method based on its ``mode`` and fetching the matched documents in a single
  batch.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence

from .backend import SearchBackend
from .config import SearchConfig
from .embeddings import Embedder, HashingEmbedder, SparseVector
from .exceptions import IndexError as IndexingError
from .models import SearchDocument, SearchQuery
from .pipeline import tokenize


class SearchIndex:
    """High-level search facade over an embedder + backend."""

    def __init__(
        self,
        backend: SearchBackend,
        *,
        embedder: Embedder | None = None,
        config: SearchConfig | None = None,
    ) -> None:
        self._backend = backend
        self._embedder = embedder or HashingEmbedder(dim=(config or SearchConfig()).embedder_dim)
        self._config = config or SearchConfig()
        if self._embedder.dim != self._config.embedder_dim:
            raise IndexingError(
                f"embedder dim {self._embedder.dim} != config dim "
                f"{self._config.embedder_dim}"
            )

    # ------------------------------------------------------------- properties

    @property
    def backend(self) -> SearchBackend:
        return self._backend

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    @property
    def config(self) -> SearchConfig:
        return self._config

    # ------------------------------------------------------------- write paths

    def index(self, documents: Iterable[SearchDocument]) -> int:
        """Embed (if needed) and upsert documents in batches.

        Returns the number of documents stored.  Re-indexing an existing id
        replaces it.
        """
        docs = list(documents)
        if not docs:
            return 0
        total = 0
        batch_size = self._config.batch_size
        for start in range(0, len(docs), batch_size):
            batch = docs[start : start + batch_size]
            total += self._index_batch(batch)
        return total

    def _index_batch(self, batch: Sequence[SearchDocument]) -> int:
        # Validate up front so a partial failure doesn't leave a half-written
        # batch in the backend.
        seen: set[str] = set()
        for doc in batch:
            if doc.id in seen:
                raise IndexingError(f"duplicate id within batch: {doc.id!r}")
            if doc.vector is not None and len(doc.vector) != self._config.embedder_dim:
                raise IndexingError(
                    f"document {doc.id!r} vector dim {len(doc.vector)} != "
                    f"{self._config.embedder_dim}"
                )
            seen.add(doc.id)

        stored = self._backend.upsert(list(batch))

        # Persist a sparse vector for every document in the batch in a single
        # call -- either the caller supplied one, or we embed from content.
        # Batching here (rather than per-document) avoids N+1 round-trips.
        vectors: dict[str, SparseVector] = {}
        for doc in batch:
            if doc.vector is not None:
                vectors[doc.id] = SparseVector.from_dense(doc.vector)
            else:
                vectors[doc.id] = self._embedder.embed(doc.content)
        self._backend.store_vectors(vectors)  # type: ignore[attr-defined]
        return stored

    def remove(self, ids: Iterable[str]) -> int:
        return self._backend.delete(ids)

    # ------------------------------------------------------------- read paths

    def _query_vector(self, query: SearchQuery) -> SparseVector:
        if query.vector is not None:
            if len(query.vector) != self._config.embedder_dim:
                raise IndexingError(
                    f"query vector dim {len(query.vector)} != "
                    f"{self._config.embedder_dim}"
                )
            return SparseVector.from_dense(query.vector)
        return self._embedder.embed(query.query)

    def _rank(
        self, query: SearchQuery, top_k: int
    ) -> list[tuple[str, float]]:
        filters = query.filters or None
        if query.mode == "semantic":
            return self._backend.search_semantic(
                self._query_vector(query), top_k=top_k, filters=filters
            )
        if query.mode == "keyword":
            return self._backend.search_keyword(
                tokenize(query.query), top_k=top_k, filters=filters
            )
        # hybrid
        return self._backend.search_hybrid(  # type: ignore[attr-defined]
            self._query_vector(query),
            tokenize(query.query),
            top_k=top_k,
            filters=filters,
        )

    def search(self, query: SearchQuery) -> list[tuple[str, float]]:
        """Run a query and return a ranked ``(id, score)`` list.

        The number of results is bounded by the configured ``max_top_k``.
        """
        top_k = self._config.clamp_top_k(query.top_k)
        ranked = self._rank(query, top_k)
        min_score = (
            query.min_score if query.min_score is not None else self._config.min_score
        )
        if min_score > 0.0:
            ranked = [(i, s) for i, s in ranked if s >= min_score]
        return ranked

    def fetch(self, ids: Iterable[str]) -> dict[str, SearchDocument]:
        """Fetch documents by id in a single batch (no N+1)."""
        return self._backend.get(ids)

    def stats(self):
        return self._backend.stats()

    def refresh_timestamps(self, documents: Iterable[SearchDocument]) -> list[SearchDocument]:
        """Return copies of ``documents`` with ``updated_at`` set to now.

        Helper for callers that want to mark a re-index as a fresh write without
        mutating the input objects (which are frozen).
        """
        now = time.time()
        out: list[SearchDocument] = []
        for doc in documents:
            out.append(
                SearchDocument(
                    id=doc.id,
                    content=doc.content,
                    metadata=doc.metadata,
                    vector=doc.vector,
                    created_at=doc.created_at,
                    updated_at=now,
                )
            )
        return out


__all__ = ["SearchIndex"]
