"""Search backend interface and the default in-memory implementation.

A :class:`SearchBackend` owns the storage and retrieval primitives: it knows
how to upsert documents, delete them, and run semantic / keyword / hybrid
queries.  The :mod:`~brain_search.index` layer composes a backend with an
embedder; the :mod:`~brain_search.service` layer adds request handling and
pagination on top.

The in-memory backend is implemented entirely with the standard library so the
module is fully functional and testable without external services.  For
production scale, :class:`~brain_search.qdrant_backend.QdrantSearchBackend`
provides the same interface backed by Qdrant.
"""

from __future__ import annotations

import math
import threading
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .config import SearchConfig
from .embeddings import SparseVector
from .exceptions import BackendError, DocumentNotFoundError
from .filters import matches as filter_matches
from .models import IndexStats, SearchDocument


class SearchBackend(ABC):
    """Abstract storage + retrieval interface."""

    @abstractmethod
    def upsert(self, documents: Sequence[SearchDocument]) -> int:
        """Insert or replace a batch of documents.  Returns the count stored."""

    @abstractmethod
    def delete(self, ids: Iterable[str]) -> int:
        """Delete documents by id.  Returns the count removed."""

    @abstractmethod
    def get(self, ids: Iterable[str]) -> dict[str, SearchDocument]:
        """Fetch documents by id (missing ids are omitted from the result)."""

    @abstractmethod
    def search_semantic(
        self,
        query_vector: SparseVector,
        *,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        """Return up to ``top_k`` ``(id, score)`` pairs by vector similarity."""

    @abstractmethod
    def search_keyword(
        self,
        query_tokens: Sequence[str],
        *,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        """Return up to ``top_k`` ``(id, score)`` pairs by BM25 lexical score."""

    @abstractmethod
    def stats(self) -> IndexStats:
        """Return summary statistics about the index."""


def _rrf_fuse(
    semantic: Sequence[tuple[str, float]],
    keyword: Sequence[tuple[str, float]],
    *,
    k: int,
    semantic_weight: float,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion of two ranked lists.

    ``score = w * 1/(k + rank_sem) + (1 - w) * 1/(k + rank_kw)`` where ranks
    are 1-based.  Documents appearing in only one list contribute a single
    term.  Results are sorted by fused score, descending.
    """
    fused: dict[str, float] = defaultdict(float)
    for rank, (doc_id, _score) in enumerate(semantic, start=1):
        fused[doc_id] += semantic_weight / (k + rank)
    for rank, (doc_id, _score) in enumerate(keyword, start=1):
        fused[doc_id] += (1.0 - semantic_weight) / (k + rank)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


class InMemorySearchBackend(SearchBackend):
    """Thread-safe, pure-Python search backend.

    Stores documents, their sparse embedding vectors, and an inverted index for
    BM25 scoring.  All public methods are guarded by a single ``RLock`` so the
    backend is safe to call concurrently from multiple threads (as an ASGI
    server would).  Read/write contention is low because operations are fast.
    """

    def __init__(self, config: SearchConfig | None = None) -> None:
        self._config = config or SearchConfig()
        self._lock = threading.RLock()
        self._documents: dict[str, SearchDocument] = {}
        self._vectors: dict[str, SparseVector] = {}
        # Inverted index: token -> {doc_id: term_frequency}
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)
        self._doc_lengths: dict[str, int] = {}
        self._total_length: int = 0
        self._last_updated: float = time.time()

    # ------------------------------------------------------------------ helpers

    @property
    def config(self) -> SearchConfig:
        return self._config

    def _avgdl(self) -> float:
        if not self._documents:
            return 0.0
        return self._total_length / len(self._documents)

    def _passes_filters(
        self, doc_id: str, filters: Mapping[str, Any] | None
    ) -> bool:
        if not filters:
            return True
        return filter_matches(self._documents[doc_id].metadata, filters)

    def _index_tokens(self, doc_id: str, tokens: Sequence[str]) -> None:
        tf: dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        for token, count in tf.items():
            self._postings[token][doc_id] = count
        self._doc_lengths[doc_id] = len(tokens)
        self._total_length += len(tokens)

    def _unindex_tokens(self, doc_id: str) -> None:
        length = self._doc_lengths.pop(doc_id, 0)
        self._total_length -= length
        # Remove the document's term frequencies from every posting it touched.
        # We track which tokens to clean up via the postings themselves.
        empty_tokens: list[str] = []
        for token, postings in self._postings.items():
            if doc_id in postings:
                del postings[doc_id]
                if not postings:
                    empty_tokens.append(token)
        for token in empty_tokens:
            del self._postings[token]

    # ------------------------------------------------------------- write paths

    def upsert(self, documents: Sequence[SearchDocument]) -> int:
        if not documents:
            return 0
        with self._lock:
            stored = 0
            for doc in documents:
                if not isinstance(doc, SearchDocument):
                    raise BackendError(
                        f"upsert expects SearchDocument, got {type(doc).__name__}"
                    )
                # Remove any prior version so re-indexing is idempotent.
                if doc.id in self._documents:
                    self._unindex_tokens(doc.id)
                self._documents[doc.id] = doc
                # Index the content for BM25 even when an explicit vector was
                # supplied, so keyword/hybrid search still works.
                from .pipeline import tokenize

                self._index_tokens(doc.id, tokenize(doc.content))
                stored += 1
            self._last_updated = time.time()
            return stored

    def store_vectors(self, vectors: Mapping[str, SparseVector]) -> None:
        """Attach pre-computed sparse vectors to already-stored documents.

        Called by the index layer after embedding.  Separated from
        :meth:`upsert` so a backend can batch vector writes independently.
        """
        with self._lock:
            for doc_id, vec in vectors.items():
                if doc_id not in self._documents:
                    raise DocumentNotFoundError(doc_id)
                if vec.dim != self._config.embedder_dim:
                    raise BackendError(
                        f"vector dim {vec.dim} != configured {self._config.embedder_dim}"
                    )
                self._vectors[doc_id] = vec

    def delete(self, ids: Iterable[str]) -> int:
        with self._lock:
            removed = 0
            for doc_id in ids:
                if doc_id in self._documents:
                    self._unindex_tokens(doc_id)
                    self._documents.pop(doc_id, None)
                    self._vectors.pop(doc_id, None)
                    removed += 1
            if removed:
                self._last_updated = time.time()
            return removed

    def get(self, ids: Iterable[str]) -> dict[str, SearchDocument]:
        with self._lock:
            return {doc_id: self._documents[doc_id] for doc_id in ids if doc_id in self._documents}

    # ------------------------------------------------------------- read paths

    def search_semantic(
        self,
        query_vector: SparseVector,
        *,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []
        with self._lock:
            scored: list[tuple[str, float]] = []
            for doc_id, vec in self._vectors.items():
                if filters and not self._passes_filters(doc_id, filters):
                    continue
                score = query_vector.dot(vec)
                scored.append((doc_id, score))
            scored.sort(key=lambda kv: kv[1], reverse=True)
            return scored[:top_k]

    def search_keyword(
        self,
        query_tokens: Sequence[str],
        *,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        if top_k <= 0 or not query_tokens:
            return []
        with self._lock:
            avgdl = self._avgdl()
            k1 = self._config.bm25_k1
            b = self._config.bm25_b
            n = len(self._documents)
            if n == 0:
                return []

            scores: dict[str, float] = defaultdict(float)
            candidate_ids: set[str] = set()
            unique_tokens = set(query_tokens)
            for token in unique_tokens:
                postings = self._postings.get(token)
                if not postings:
                    continue
                df = len(postings)
                # BM25 IDF with +1 smoothing; clamped at 0 to avoid negatives.
                idf = self._bm25_idf(n, df)
                for doc_id, tf in postings.items():
                    if filters and not self._passes_filters(doc_id, filters):
                        continue
                    candidate_ids.add(doc_id)
                    dl = self._doc_lengths.get(doc_id, 0)
                    denom = tf + k1 * (1.0 - b + b * (dl / avgdl if avgdl else 0.0))
                    if denom == 0:
                        continue
                    scores[doc_id] += idf * (tf * (k1 + 1.0)) / denom

            scored = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            return scored[:top_k]

    @staticmethod
    def _bm25_idf(n: int, df: int) -> float:
        """Standard BM25 IDF with the +1 smoothing that keeps it non-negative."""
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search_hybrid(
        self,
        query_vector: SparseVector,
        query_tokens: Sequence[str],
        *,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []
        # Over-fetch from each channel so fusion has enough candidates to
        # produce a meaningful top_k after de-duplication.
        fetch = max(top_k * 3, self._config.max_top_k)
        fetch = min(fetch, self._config.max_top_k)
        semantic = self.search_semantic(query_vector, top_k=fetch, filters=filters)
        keyword = self.search_keyword(query_tokens, top_k=fetch, filters=filters)
        fused = _rrf_fuse(
            semantic,
            keyword,
            k=self._config.rrf_k,
            semantic_weight=self._config.hybrid_semantic_weight,
        )
        return fused[:top_k]

    def stats(self) -> IndexStats:
        with self._lock:
            return IndexStats(
                count=len(self._documents),
                dim=self._config.embedder_dim,
                last_updated=self._last_updated,
            )


__all__ = ["SearchBackend", "InMemorySearchBackend", "_rrf_fuse"]
