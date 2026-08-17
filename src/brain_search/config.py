"""Configuration for the brain search module.

A single :class:`SearchConfig` dataclass captures every tunable knob so that
the search service can be constructed deterministically from environment
variables or explicit arguments.  Keeping all configuration in one immutable
value object makes request handlers trivially stateless: the same config can
be shared across every replica in a horizontally-scaled deployment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name!r} must be an integer, got {raw!r}"
        ) from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name!r} must be a float, got {raw!r}"
        ) from exc


MAX_PAGE_SIZE = 100
DEFAULT_PAGE_SIZE = 20
MAX_TOP_K = 200


@dataclass(frozen=True)
class SearchConfig:
    """Immutable configuration for the search service.

    Attributes
    ----------
    embedder_dim:
        Dimensionality of the embedding vectors produced by the configured
        embedder.  Must be constant for the lifetime of an index so that
        stored vectors remain comparable.
    batch_size:
        Number of documents processed per upsert batch.  Batching prevents
        unbounded single requests and amortises per-batch overhead.
    max_top_k:
        Hard ceiling on the number of results a single query may return.
    default_page_size:
        Page size used when a caller does not specify one.
    max_page_size:
        Hard ceiling on requested page sizes.
    bm25_k1, bm25_b:
        BM25 term-frequency saturation and length-normalisation parameters.
    rrf_k:
        Constant used by Reciprocal Rank Fusion.  The standard value of 60
        dampens the influence of highly-ranked items.
    hybrid_semantic_weight:
        Weight applied to the semantic ranking when fusing hybrid results.
        The keyword weight is ``1 - hybrid_semantic_weight``.
    min_score:
        Results with a fused score below this threshold are filtered out.
    """

    embedder_dim: int = 1024
    batch_size: int = 256
    max_top_k: int = MAX_TOP_K
    default_page_size: int = DEFAULT_PAGE_SIZE
    max_page_size: int = MAX_PAGE_SIZE
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60
    hybrid_semantic_weight: float = 0.6
    min_score: float = 0.0

    collection: str = "brain"

    # Optional backend connection settings (used by the Qdrant backend).
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None

    extra: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.embedder_dim <= 0:
            raise ValueError("embedder_dim must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not (0.0 <= self.hybrid_semantic_weight <= 1.0):
            raise ValueError("hybrid_semantic_weight must be in [0, 1]")
        if self.max_page_size < 1:
            raise ValueError("max_page_size must be >= 1")
        if self.default_page_size < 1 or self.default_page_size > self.max_page_size:
            raise ValueError("default_page_size must be within [1, max_page_size]")
        if self.bm25_k1 < 0:
            raise ValueError("bm25_k1 must be non-negative")
        if not (0.0 <= self.bm25_b <= 1.0):
            raise ValueError("bm25_b must be in [0, 1]")
        if self.rrf_k <= 0:
            raise ValueError("rrf_k must be positive")

    @classmethod
    def from_env(cls) -> SearchConfig:
        """Build a config from ``BRAIN_SEARCH_*`` environment variables."""
        return cls(
            embedder_dim=_env_int("BRAIN_SEARCH_EMBEDDER_DIM", 1024),
            batch_size=_env_int("BRAIN_SEARCH_BATCH_SIZE", 256),
            max_top_k=_env_int("BRAIN_SEARCH_MAX_TOP_K", MAX_TOP_K),
            default_page_size=_env_int("BRAIN_SEARCH_DEFAULT_PAGE_SIZE", DEFAULT_PAGE_SIZE),
            max_page_size=_env_int("BRAIN_SEARCH_MAX_PAGE_SIZE", MAX_PAGE_SIZE),
            rrf_k=_env_int("BRAIN_SEARCH_RRF_K", 60),
            hybrid_semantic_weight=_env_float("BRAIN_SEARCH_HYBRID_SEMANTIC_WEIGHT", 0.6),
            min_score=_env_float("BRAIN_SEARCH_MIN_SCORE", 0.0),
            bm25_k1=_env_float("BRAIN_SEARCH_BM25_K1", 1.5),
            bm25_b=_env_float("BRAIN_SEARCH_BM25_B", 0.75),
            collection=os.environ.get("BRAIN_SEARCH_COLLECTION", "brain"),
            qdrant_url=os.environ.get("BRAIN_SEARCH_QDRANT_URL") or None,
            qdrant_api_key=os.environ.get("BRAIN_SEARCH_QDRANT_API_KEY") or None,
        )

    def paginate(self, page: int | None, page_size: int | None) -> tuple[int, int]:
        """Resolve caller-supplied pagination against configured limits.

        Returns a ``(page, page_size)`` tuple guaranteed to satisfy
        ``1 <= page`` and ``1 <= page_size <= max_page_size``.
        """
        resolved_page = 1 if page is None else page
        if resolved_page < 1:
            raise ValueError("page must be >= 1")
        resolved_size = self.default_page_size if page_size is None else page_size
        if resolved_size < 1:
            raise ValueError("page_size must be >= 1")
        resolved_size = min(resolved_size, self.max_page_size)
        return resolved_page, resolved_size

    def clamp_top_k(self, top_k: int | None) -> int:
        """Clamp a requested ``top_k`` to the configured maximum."""
        if top_k is None:
            return self.max_top_k
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        return min(top_k, self.max_top_k)


__all__ = ["SearchConfig"]
