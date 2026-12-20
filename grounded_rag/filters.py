"""Metadata filters applied at query time.

A filter is a dict ``{field: condition}``; every field must match (AND). Conditions:

- a plain value: equality (strings compared accent/case-insensitively), e.g. ``{"competition": "Euro 2024"}``
- ``{"in": [...]}``: membership
- ``{"gte": x, "lte": y, "gt": .., "lt": ..}``: range (numbers, or ISO dates as strings)
- ``{"contains": "..."}``: substring (accent/case-insensitive)
- ``{"ne": value}``: inequality

Fields are looked up in ``chunk.meta`` (front matter, heading_path, level, ...) then on the chunk itself
(``doc``, ``section``, ``page``). A chunk without the field never matches.
"""
from __future__ import annotations

from .text import fold

_MISSING = object()
_OPS = {"in", "gte", "lte", "gt", "lt", "contains", "ne", "eq"}


def _get(chunk, name: str):
    if name in chunk.meta:
        return chunk.meta[name]
    return getattr(chunk, name, _MISSING) if name in {"doc", "section", "page", "id"} else _MISSING


def _norm(v):
    return fold(v).strip() if isinstance(v, str) else v


def _eq(a, b) -> bool:
    if isinstance(a, list):
        return any(_eq(x, b) for x in a)
    return _norm(a) == _norm(b)


def _cmp(a, b, op: str) -> bool:
    try:
        if op == "gte":
            return a >= b
        if op == "lte":
            return a <= b
        if op == "gt":
            return a > b
        return a < b
    except TypeError:
        return False


def matches(chunk, filters: dict | None) -> bool:
    if not filters:
        return True
    for name, cond in filters.items():
        value = _get(chunk, name)
        if value is _MISSING or value is None:
            return False
        if isinstance(cond, dict) and cond and set(cond) <= _OPS:
            for op, arg in cond.items():
                if op == "eq" and not _eq(value, arg):
                    return False
                if op == "ne" and _eq(value, arg):
                    return False
                if op == "in" and not any(_eq(value, x) for x in arg):
                    return False
                if op == "contains" and fold(str(arg)) not in fold(str(value)):
                    return False
                if op in {"gte", "lte", "gt", "lt"} and not _cmp(value, arg, op):
                    return False
        elif not _eq(value, cond):
            return False
    return True


def mask(chunks, filters: dict | None):
    """Boolean list: which chunks pass the filters (all True when there is no filter)."""
    return [matches(c, filters) for c in chunks]


def parse_cli_filters(items: list[str] | None) -> dict:
    """``["competition=Euro 2024", "year>=2022", "team~PSG"]`` -> filter dict (CLI helper)."""
    out: dict = {}
    for item in items or []:
        for sym, op in ((">=", "gte"), ("<=", "lte"), ("~", "contains"), ("!=", "ne"), ("=", None)):
            if sym in item:
                key, _, raw = item.partition(sym)
                key, raw = key.strip(), raw.strip()
                val: object = raw
                try:
                    val = int(raw)
                except ValueError:
                    try:
                        val = float(raw)
                    except ValueError:
                        pass
                if op is None:
                    if "," in raw:
                        out[key] = {"in": [v.strip() for v in raw.split(",")]}
                    else:
                        out[key] = val
                else:
                    out.setdefault(key, {}) if isinstance(out.get(key), dict) else out.__setitem__(key, {})
                    out[key][op] = val
                break
        else:
            raise ValueError(f"filter {item!r}: expected key=value, key>=x, key<=x, key~text or key!=value")
    return out
