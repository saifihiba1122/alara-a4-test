"""Text processing pipeline: normalisation, tokenisation, stop-word removal.

Pure functions, no global state, fully deterministic.  Being stateless is a
hard requirement for horizontal scalability: any replica can tokenise a query
identically without coordinating with its peers.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence

# A compact, language-agnostic stop list covering English function words.
# Kept small on purpose so domain-specific terms (which often look like stop
# words, e.g. "how", "why" in a knowledge base) are not over-pruned.
_STOPWORDS = frozenset(
    """
    a an and are as at be by for from has have in is it its of on or that the
    to was were will with
    """.split()
)

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def normalize(text: str) -> str:
    """Lower-case and strip accents/diacritics from ``text``.

    Unicode is decomposed to NFD form and combining marks are dropped so that
    ``café`` and ``cafe`` tokenize identically.
    """
    if not isinstance(text, str):
        raise TypeError("normalize() expects a string")
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower()


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Tokenise ``text`` into a list of lowercase word tokens.

    Tokens are maximal runs of alphanumeric characters (underscores treated as
    separators).  Stop words are removed unless ``remove_stopwords`` is False.
    """
    normalized = normalize(text)
    tokens = _WORD_RE.findall(normalized)
    if remove_stopwords:
        return [t for t in tokens if t not in _STOPWORDS]
    return tokens


def tokenize_batch(texts: Iterable[str], *, remove_stopwords: bool = True) -> list[list[str]]:
    """Tokenise a batch of texts, preserving order."""
    return [tokenize(t, remove_stopwords=remove_stopwords) for t in texts]


def join_tokens(tokens: Sequence[str]) -> str:
    """Inverse of :func:`tokenize` sufficient for display/debugging."""
    return " ".join(tokens)


__all__ = ["normalize", "tokenize", "tokenize_batch", "join_tokens", "_STOPWORDS"]
