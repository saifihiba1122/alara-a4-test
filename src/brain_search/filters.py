"""Metadata filter evaluation.

Filters are plain dicts so they can be serialised across a network.  The
grammar supports:

* equality:      ``{"source": "memory"}``
* comparison:    ``{"score": {"$gte": 0.5}}``, ``$lte``, ``$gt``, ``$lt``
* membership:    ``{"agent_id": {"$in": ["a1", "a2"]}}``
* negation:      ``{"source": {"$ne": "memory"}}``

The evaluator is a pure function over a metadata mapping, so it can be shared
by every backend (in-memory and Qdrant) and tested in isolation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .exceptions import QueryError
from .models import FilterValue

COMPARATORS = frozenset({"$eq", "$ne", "$gte", "$gt", "$lte", "$lt", "$in"})


def _matches_operator(value: FilterValue | None, op: str, target: Any) -> bool:
    if op == "$eq":
        return value == target
    if op == "$ne":
        return value != target
    if op == "$in":
        if not isinstance(target, (list, tuple, set)):
            raise QueryError("$in target must be a list/tuple/set")
        return value in target
    # Remaining operators require comparable, numeric values.
    if value is None:
        return False
    try:
        v = float(value)  # type: ignore[arg-type]
        t = float(target)
    except (TypeError, ValueError) as exc:
        raise QueryError(
            f"operator {op} requires numeric values, got {value!r} / {target!r}"
        ) from exc
    if op == "$gte":
        return v >= t
    if op == "$gt":
        return v > t
    if op == "$lte":
        return v <= t
    if op == "$lt":
        return v < t
    raise QueryError(f"unknown operator {op!r}")


def matches(metadata: Mapping[str, FilterValue], predicate: Mapping[str, Any]) -> bool:
    """Return True if ``metadata`` satisfies every clause in ``predicate``.

    An empty predicate matches everything.
    """
    for field, condition in predicate.items():
        value = metadata.get(field)
        if isinstance(condition, dict) and condition and all(
            k.startswith("$") for k in condition
        ):
            for op, target in condition.items():
                if op not in COMPARATORS:
                    raise QueryError(f"unknown operator {op!r} for field {field!r}")
                if not _matches_operator(value, op, target):
                    return False
        else:
            # Bare value == equality.
            if not _matches_operator(value, "$eq", condition):
                return False
    return True


__all__ = ["matches", "COMPARATORS"]
