"""Optional Qdrant-backed search backend.

This module provides the same :class:`~brain_search.backend.SearchBackend`
contract as :class:`~brain_search.backend.InMemorySearchBackend` but delegates
storage and vector search to a `Qdrant <https://qdrant.tech>`_ server, which is
the right choice for production-scale corpora.

``qdrant-client`` is an optional dependency: importing this module does not
fail, but constructing :class:`QdrantSearchBackend` without the package
installed raises a clear :class:`~brain_search.exceptions.ConfigurationError`.
The test suite skips Qdrant tests when the client is absent.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .backend import SearchBackend
from .config import SearchConfig
from .embeddings import SparseVector
from .exceptions import BackendError, ConfigurationError
from .models import IndexStats, SearchDocument
from .pipeline import tokenize

try:  # pragma: no cover - exercised only when the optional dep is present
    from qdrant_client import QdrantClient  # type: ignore
    from qdrant_client.http import models as qmodels  # type: ignore

    _HAS_QDRANT = True
except ImportError:  # pragma: no cover
    _HAS_QDRANT = False
    QdrantClient = None  # type: ignore[assignment]
    qmodels = None  # type: ignore[assignment]


def _require_qdrant() -> None:
    if not _HAS_QDRANT:
        raise ConfigurationError(
            "qdrant-client is not installed. Install it with "
            "`pip install qdrant-client` to use QdrantSearchBackend."
        )


class QdrantSearchBackend(SearchBackend):
    """Production search backend backed by a Qdrant server."""

    def __init__(
        self,
        config: SearchConfig | None = None,
        *,
        client: Any = None,
    ) -> None:
        _require_qdrant()
        self._config = config or SearchConfig()
        if client is not None:
            self._client = client
        elif self._config.qdrant_url:
            self._client = QdrantClient(  # type: ignore[misc]
                url=self._config.qdrant_url,
                api_key=self._config.qdrant_api_key,
            )
        else:
            raise ConfigurationError(
                "QdrantSearchBackend requires either an injected client or "
                "qdrant_url set on the SearchConfig."
            )
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        collections = self._client.get_collections().collections
        names = {c.name for c in collections}
        if self._config.collection in names:
            return
        self._client.create_collection(
            collection_name=self._config.collection,
            vectors_config=qmodels.VectorParams(
                size=self._config.embedder_dim,
                distance=qmodels.Distance.COSINE,
            ),
        )

    # ------------------------------------------------------------- write paths

    def upsert(self, documents: Sequence[SearchDocument]) -> int:
        if not documents:
            return 0
        points = [
            qmodels.PointStruct(
                id=doc.id,
                vector=self._vector_payload(doc),
                payload={
                    "content": doc.content,
                    "metadata": dict(doc.metadata),
                    "created_at": doc.created_at,
                    "updated_at": doc.updated_at,
                },
            )
            for doc in documents
        ]
        self._client.upsert(collection_name=self._config.collection, points=points)
        return len(points)

    def store_vectors(self, vectors: Mapping[str, SparseVector]) -> None:
        # Qdrant stores vectors at upsert time; this is a no-op kept for
        # interface parity with InMemorySearchBackend.
        return None

    def delete(self, ids: Iterable[str]) -> int:
        id_list = list(ids)
        if not id_list:
            return 0
        # Qdrant supports selectors by point id.
        self._client.delete(
            collection_name=self._config.collection,
            points_selector=qmodels.PointIdsList(points=id_list),
        )
        return len(id_list)

    def get(self, ids: Iterable[str]) -> dict[str, SearchDocument]:
        id_list = list(ids)
        if not id_list:
            return {}
        points = self._client.retrieve(
            collection_name=self._config.collection,
            ids=id_list,
            with_payload=True,
            with_vectors=False,
        )
        out: dict[str, SearchDocument] = {}
        for point in points:
            payload = point.payload or {}
            out[str(point.id)] = SearchDocument(
                id=str(point.id),
                content=payload.get("content", ""),
                metadata=payload.get("metadata", {}),
                created_at=payload.get("created_at", 0.0),
                updated_at=payload.get("updated_at", 0.0),
            )
        return out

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
        results = self._client.search(
            collection_name=self._config.collection,
            query_vector=query_vector.to_dense(),
            limit=top_k,
            query_filter=self._build_filter(filters),
        )
        return [(str(r.id), float(r.score)) for r in results]

    def search_keyword(
        self,
        query_tokens: Sequence[str],
        *,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        # Qdrant has no native BM25; emulate with a payload text match on the
        # query tokens.  For true lexical scoring use the in-memory backend or
        # a dedicated full-text index; this keeps the interface usable.
        if top_k <= 0 or not query_tokens:
            return []
        unique_query_tokens = set(query_tokens)
        results = self._client.scroll(
            collection_name=self._config.collection,
            scroll_filter=self._build_filter(filters),
            limit=top_k,
        )[0]
        scored = []
        for point in results:
            payload = point.payload or {}
            content = payload.get("content", "")
            # Simple overlap-ratio score as a fallback keyword signal.
            content_tokens = set(tokenize(content))
            overlap = sum(1 for t in unique_query_tokens if t in content_tokens)
            if overlap:
                scored.append((str(point.id), overlap / len(unique_query_tokens)))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored[:top_k]

    def search_hybrid(
        self,
        query_vector: SparseVector,
        query_tokens: Sequence[str],
        *,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        # Delegate to the in-memory RRF fusion over Qdrant's two channels.
        from .backend import _rrf_fuse

        fetch = min(max(top_k * 3, 10), self._config.max_top_k)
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
        info = self._client.get_collection(self._config.collection)
        return IndexStats(
            count=info.points_count or 0,
            dim=self._config.embedder_dim,
            last_updated=float(info.last_update_time.timestamp())
            if info.last_update_time
            else 0.0,
        )

    # ------------------------------------------------------------- internals

    def _vector_payload(self, doc: SearchDocument) -> list[float]:
        if doc.vector is not None:
            if len(doc.vector) != self._config.embedder_dim:
                raise BackendError(
                    f"document {doc.id!r} vector dim {len(doc.vector)} != "
                    f"configured {self._config.embedder_dim}"
                )
            return list(doc.vector)
        # No pre-computed vector: caller (index layer) must embed first.
        # Returning zeros is invalid for cosine, so raise instead.
        raise BackendError(
            f"document {doc.id!r} has no vector; embed before upserting to Qdrant"
        )

    def _build_filter(self, filters: Mapping[str, Any] | None) -> Any:
        if not filters:
            return None
        must: list[Any] = []
        for field, condition in filters.items():
            if isinstance(condition, dict) and condition and all(
                k.startswith("$") for k in condition
            ):
                for op, target in condition.items():
                    must.append(self._condition(field, op, target))
            else:
                must.append(
                    qmodels.FieldCondition(
                        key=f"metadata.{field}",
                        match=qmodels.MatchValue(value=condition),
                    )
                )
        return qmodels.Filter(must=must)

    def _condition(self, field: str, op: str, target: Any) -> Any:
        key = f"metadata.{field}"
        if op == "$eq":
            return qmodels.FieldCondition(
                key=key, match=qmodels.MatchValue(value=target)
            )
        if op == "$ne":
            return qmodels.Filter(
                must_not=[qmodels.FieldCondition(
                    key=key, match=qmodels.MatchValue(value=target)
                )]
            )
        if op == "$in":
            return qmodels.FieldCondition(
                key=key, match=qmodels.MatchAny(any=list(target))
            )
        if op in {"$gte", "$gt", "$lte", "$lt"}:
            ranges = {
                "$gte": "gte", "$gt": "gt", "$lte": "lte", "$lt": "lt",
            }
            kwargs = {ranges[op]: target}
            return qmodels.FieldCondition(key=key, range=qmodels.Range(**kwargs))
        raise BackendError(f"unsupported operator {op!r} for Qdrant backend")


__all__ = ["QdrantSearchBackend", "_HAS_QDRANT"]
