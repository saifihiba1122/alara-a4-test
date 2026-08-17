"""Embedding interfaces and pure-Python implementations.

An :class:`Embedder` converts text into a fixed-dimension, L2-normalised vector
that can be compared with a dot product (== cosine similarity).  Two
implementations ship with the module:

* :class:`HashingEmbedder` - stateless feature-hashing (the default).  It needs
  no fitted vocabulary, so every replica produces identical vectors for the same
  text.  This is what makes the search service horizontally scalable.
* :class:`TfidfEmbedder` - a fitted TF-IDF embedder with a growing vocabulary.
  More accurate for a fixed corpus, but stateful and therefore single-writer.

Vectors are stored sparsely (as ``SparseVector``) to keep memory and dot-product
cost proportional to the number of unique tokens rather than the dimensionality.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from .pipeline import tokenize


@dataclass(frozen=True)
class SparseVector:
    """A sparse vector stored as ``{index: weight}`` with a known dimension.

    Vectors are expected to be L2-normalised so that :meth:`dot` is the cosine
    similarity.  :meth:`norm` and :meth:`normalize` make this invariant easy to
    maintain.
    """

    values: dict[int, float] = field(default_factory=dict)
    dim: int = 0

    def __post_init__(self) -> None:
        if self.dim < 0:
            raise ValueError("dim must be non-negative")
        for idx in self.values:
            if not 0 <= idx < self.dim:
                raise ValueError(f"index {idx} out of range for dim {self.dim}")

    def __len__(self) -> int:
        return len(self.values)

    def dot(self, other: SparseVector) -> float:
        """Dot product; iterates over the smaller side for efficiency."""
        if self.dim != other.dim:
            raise ValueError(
                f"dimension mismatch: {self.dim} vs {other.dim}"
            )
        if len(self.values) <= len(other.values):
            small, large = self.values, other.values
        else:
            small, large = other.values, self.values
        total = 0.0
        for idx, weight in small.items():
            other_w = large.get(idx)
            if other_w is not None:
                total += weight * other_w
        return total

    def norm(self) -> float:
        return math.sqrt(sum(w * w for w in self.values.values()))

    def normalize(self) -> SparseVector:
        n = self.norm()
        if n == 0.0:
            return SparseVector(dim=self.dim)
        return SparseVector(
            values={idx: w / n for idx, w in self.values.items()},
            dim=self.dim,
        )

    def to_dense(self) -> list[float]:
        out = [0.0] * self.dim
        for idx, weight in self.values.items():
            out[idx] = weight
        return out

    @classmethod
    def from_dense(cls, values: Sequence[float]) -> SparseVector:
        sparse = {i: float(w) for i, w in enumerate(values) if w != 0.0}
        return cls(values=sparse, dim=len(values))


class Embedder:
    """Abstract embedder.  Subclasses must implement :meth:`embed`."""

    @property
    def dim(self) -> int:  # pragma: no cover - abstract
        raise NotImplementedError

    def embed(self, text: str) -> SparseVector:
        raise NotImplementedError

    def embed_batch(self, texts: Iterable[str]) -> list[SparseVector]:
        return [self.embed(t) for t in texts]


def _sign(token: str) -> int:
    """Deterministic +/- 1 sign for a token, used for signed feature hashing."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    # Use the high bit of the digest as the sign.
    return -1 if digest[0] & 0x80 else 1


def _index(token: str, dim: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % dim


class HashingEmbedder(Embedder):
    """Stateless feature-hashing embedder with sublinear TF scaling.

    Each token is hashed to a dimension index and a sign.  Weights use
    ``1 + log(tf)`` (sublinear term frequency) which dampens the effect of
    repeated terms.  The resulting vector is L2-normalised so similarity is
    bounded to ``[-1, 1]``.

    Because there is no fitted state, two instances with the same ``dim``
    always agree -- ideal for stateless, horizontally-scaled deployments.
    """

    def __init__(self, dim: int = 1024, *, sublinear_tf: bool = True) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim
        self._sublinear_tf = sublinear_tf

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> SparseVector:
        tokens = tokenize(text)
        counts: dict[int, float] = {}
        for token in tokens:
            idx = _index(token, self._dim)
            sign = _sign(token)
            counts[idx] = counts.get(idx, 0.0) + sign
        if self._sublinear_tf:
            counts = {
                idx: (math.copysign(1.0, w) * (1.0 + math.log(abs(w))))
                for idx, w in counts.items()
                if w != 0.0
            }
        else:
            counts = {idx: w for idx, w in counts.items() if w != 0.0}
        vec = SparseVector(values=counts, dim=self._dim)
        return vec.normalize()


class TfidfEmbedder(Embedder):
    """Fitted TF-IDF embedder with an incremental vocabulary.

    Unlike :class:`HashingEmbedder` this embedder maintains document-frequency
    statistics, so it must be ``fit`` on a corpus before use and is stateful.
    Useful for a single-writer index that can re-fit; not appropriate for
    read replicas that never see writes.
    """

    def __init__(self, dim: int = 4096) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim
        self._df: dict[str, int] = {}
        self._doc_count: int = 0
        self._idf: dict[str, float] = {}

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def vocabulary_size(self) -> int:
        return len(self._df)

    def fit(self, texts: Iterable[str]) -> TfidfEmbedder:
        for text in texts:
            self._doc_count += 1
            seen = set(tokenize(text))
            for token in seen:
                self._df[token] = self._df.get(token, 0) + 1
        self._recompute_idf()
        return self

    def partial_fit(self, text: str) -> None:
        """Update statistics with a single document (incremental indexing)."""
        self._doc_count += 1
        for token in set(tokenize(text)):
            self._df[token] = self._df.get(token, 0) + 1
        self._recompute_idf()

    def _recompute_idf(self) -> None:
        if self._doc_count == 0:
            self._idf = {}
            return
        n = self._doc_count
        # Smoothed IDF so a term appearing in every document does not vanish.
        self._idf = {
            token: math.log((1 + n) / (1 + df)) + 1.0
            for token, df in self._df.items()
        }

    def embed(self, text: str) -> SparseVector:
        if not self._idf:
            raise RuntimeError("TfidfEmbedder must be fit before embedding")
        tokens = tokenize(text)
        if not tokens:
            return SparseVector(dim=self._dim)
        tf: dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        values: dict[int, float] = {}
        for token, count in tf.items():
            idf = self._idf.get(token)
            if idf is None:
                # Unseen at fit time: use the smoothed default for n=doc_count.
                idf = math.log((1 + self._doc_count) / 1) + 1.0
            weight = (1.0 + math.log(count)) * idf
            idx = _index(token, self._dim)
            sign = _sign(token)
            values[idx] = values.get(idx, 0.0) + sign * weight
        vec = SparseVector(values=values, dim=self._dim)
        return vec.normalize()


__all__ = [
    "SparseVector",
    "Embedder",
    "HashingEmbedder",
    "TfidfEmbedder",
]
