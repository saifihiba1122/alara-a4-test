# SEARCH-001: Add search functionality to brain

**Type:** module
**Status:** implemented

## Summary

Adds `brain_search`, a self-contained search module providing hybrid
(semantic + lexical) retrieval over an indexed document corpus. The module is
the search capability backing the brain repository's memory and agent services.

## Goals

- Index documents (memories, agent outputs, knowledge) and retrieve them by
  natural-language query.
- Support three retrieval modes: **semantic** (dense vector similarity),
  **keyword** (BM25), and **hybrid** (Reciprocal Rank Fusion of both).
- Be runnable with **zero third-party dependencies** (pure-Python core) while
  offering a production-scale backend (Qdrant) and an HTTP layer (FastAPI) as
  opt-in extras.
- Scale horizontally: stateless embedder + stateless request handlers.

## Design

```
                ┌──────────────┐
   documents ─▶ │ SearchService│ ─▶ handle_index / handle_search / ...
                └──────┬───────┘
                       │
                ┌──────▼──────┐
                │ SearchIndex │  embeds (if needed), batches writes,
                └──────┬──────┘  dispatches queries, fetches in batch (no N+1)
                       │
            ┌──────────┴──────────┐
            │ SearchBackend       │  InMemorySearchBackend (default, pure Python)
            │   + Embedder        │  QdrantSearchBackend  (opt-in, production)
            └─────────────────────┘
```

### Key decisions

- **Stateless embedder (`HashingEmbedder`).** Feature hashing with a fixed
  dimension needs no fitted vocabulary, so every replica produces identical
  vectors for identical input — a hard requirement for horizontal scaling.
- **Sparse vectors.** Embeddings are stored as `{index: weight}` dicts so
  similarity is O(unique tokens), not O(dim). `SparseVector` is L2-normalised
  so `dot == cosine`.
- **BM25 + RRF.** Keyword scoring uses standard BM25 with smoothed IDF. Hybrid
  fusion uses Reciprocal Rank Fusion (`k=60`) with a configurable semantic
  weight, the standard, robust approach when the two channels' scores are not
  directly comparable.
- **Batching everywhere.** `index()` writes in `batch_size` chunks and stores
  all vectors for a batch in a single call — no N+1 round-trips.
- **Pagination by default.** `handle_search` always returns a `SearchPage`
  with `page`, `page_size`, `total`, `total_pages`; page sizes are clamped to
  `max_page_size`. No endpoint returns an unbounded collection.
- **Filtering.** Metadata filters support equality, `$ne`, `$gte/$gt/$lte/$lt`,
  and `$in`, evaluated by a shared pure function used by both backends.

## Public API

```python
from brain_search import build_service

service = build_service()                       # in-memory, zero deps

service.handle_index({"documents": [
    {"id": "1", "content": "The brain stores episodic memory",
     "metadata": {"source": "memory"}},
]})

service.handle_search({
    "query": "episodic memory",
    "mode": "hybrid",          # "semantic" | "keyword" | "hybrid"
    "page": 1,
    "page_size": 20,
    "filters": {"source": "memory"},
})

service.handle_stats()
service.handle_delete({"ids": ["1"]})
```

## Backends

| Backend                 | When to use                       | Dependencies     |
|-------------------------|-----------------------------------|------------------|
| `InMemorySearchBackend` | Tests, small corpora, single-box  | none             |
| `QdrantSearchBackend`   | Production scale, persistence     | `qdrant-client`  |

Swap via the factory:

```python
build_service(SearchConfig(qdrant_url="http://qdrant:6333"), backend_kind="qdrant")
```

## HTTP layer (optional)

`brain_search.app.create_app()` returns a FastAPI app exposing
`POST /documents`, `DELETE /documents`, `POST /search`, `GET /stats`,
`GET /health`. Requires `fastapi`.

## Testing

```
python -m pytest
```

141 tests, 95% line coverage. Qdrant tests use an injected fake client (no live
server required); FastAPI tests use `TestClient`. Both are skipped when their
optional dependency is absent.

## Scalability checklist

- [x] Paginated list endpoints — `handle_search` returns `SearchPage`.
- [x] No unbounded collections — `top_k` and `page_size` are clamped.
- [x] No N+1 — matched documents are fetched in a single batch.
- [x] Stateless handlers — `SearchService` holds only an injected index; the
      default embedder carries no fitted state, so replicas are interchangeable.
- [x] Indexing is batched — `batch_size` controls write chunking.
