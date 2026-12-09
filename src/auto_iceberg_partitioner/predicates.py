"""Predicate evaluation against file statistics (pruning) and against rows (selectivity)."""

from __future__ import annotations

from typing import Iterable, MutableMapping

import numpy as np
from pyiceberg import expressions as E
from pyiceberg import types as T

from . import values as V
from .metadata import FileSet
from .model import Predicate
from .transforms import bucket_ids


def _str_upper(prefix: str) -> str:
    return prefix + "\U0010ffff"


def predicate_file_mask(p: Predicate, files: FileSet) -> np.ndarray:
    """Files that *may* contain rows matching ``p`` (Iceberg-style min/max + bucket pruning)."""
    n = len(files)
    if p.column not in files.lo:
        return np.ones(n, dtype=bool)
    lo, hi = files.lo[p.column], files.hi[p.column]
    nulls, rows = files.nulls[p.column], files.rows
    all_null = nulls == rows
    op, vals = p.op, p.values

    if op == "is_null":
        return nulls != 0
    if op == "not_null":
        return ~all_null
    if any(v is None for v in vals):
        return np.zeros(n, dtype=bool)  # comparisons with NULL match nothing

    if op == "eq":
        m = (lo <= vals[0]) & (hi >= vals[0])
    elif op == "lt":
        m = lo < vals[0]
    elif op == "le":
        m = lo <= vals[0]
    elif op == "gt":
        m = hi > vals[0]
    elif op == "ge":
        m = hi >= vals[0]
    elif op == "between":
        m = (hi >= vals[0]) & (lo <= vals[1])
    elif op == "in":
        m = _in_mask(lo, hi, vals)
    elif op == "starts_with":
        m = (hi >= vals[0]) & (lo <= _str_upper(vals[0]))
    else:  # pragma: no cover
        m = np.ones(n, dtype=bool)
    m = np.asarray(m, dtype=bool) & ~all_null

    if op in ("eq", "in"):
        t = files.types.get(p.column)
        for (col, nb), ids in files.buckets.items():
            if col == p.column and t is not None:
                allowed = bucket_ids(vals, nb, t)
                m &= (ids < 0) | np.isin(ids, allowed)
    return m


def _in_mask(lo: np.ndarray, hi: np.ndarray, vals: tuple) -> np.ndarray:
    if lo.dtype != object and len(vals) > 16:
        v = np.sort(np.asarray(vals, dtype=np.float64))
        idx = np.searchsorted(v, lo, side="left")
        ok = idx < len(v)
        out = np.zeros(len(lo), dtype=bool)
        out[ok] = v[idx[ok]] <= hi[ok]
        return out
    out = np.zeros(len(lo), dtype=bool)
    for x in vals:
        out |= np.asarray((lo <= x) & (hi >= x), dtype=bool)
    return out


def file_mask(
    predicates: Iterable[Predicate],
    files: FileSet,
    cache: MutableMapping[Predicate, np.ndarray] | None = None,
) -> np.ndarray:
    m = np.ones(len(files), dtype=bool)
    for p in predicates:
        if cache is not None:
            pm = cache.get(p)
            if pm is None:
                pm = cache[p] = predicate_file_mask(p, files)
        else:
            pm = predicate_file_mask(p, files)
        m &= pm
    return m


def row_mask(p: Predicate, arr: np.ndarray) -> np.ndarray:
    """Rows of an encoded column array matching ``p`` (SQL semantics: NULL never matches)."""
    nulls = V.null_mask(arr)
    if p.op == "is_null":
        return nulls
    if p.op == "not_null":
        return ~nulls
    if any(v is None for v in p.values):
        return np.zeros(len(arr), dtype=bool)
    if V.is_string_array(arr):
        a = np.where(nulls, "", arr)
    else:
        a = arr
    vals = p.values
    with np.errstate(invalid="ignore"):
        if p.op == "eq":
            m = a == vals[0]
        elif p.op == "lt":
            m = a < vals[0]
        elif p.op == "le":
            m = a <= vals[0]
        elif p.op == "gt":
            m = a > vals[0]
        elif p.op == "ge":
            m = a >= vals[0]
        elif p.op == "between":
            m = (a >= vals[0]) & (a <= vals[1])
        elif p.op == "in":
            m = np.isin(a, np.array(vals, dtype=a.dtype))
        elif p.op == "starts_with":
            m = np.char.startswith(a.astype(str), vals[0])
        else:  # pragma: no cover
            m = np.ones(len(arr), dtype=bool)
    return np.asarray(m, dtype=bool) & ~nulls


def to_iceberg_expression(p: Predicate, t: T.IcebergType) -> E.BooleanExpression:
    """Convert a predicate to a pyiceberg row filter (used for ground-truth planning)."""
    c = p.column
    if p.op == "is_null":
        return E.IsNull(c)
    if p.op == "not_null":
        return E.NotNull(c)
    vals = [V.to_iceberg_literal(v, t) for v in p.values]
    if p.op == "eq":
        return E.EqualTo(c, vals[0])
    if p.op == "lt":
        return E.LessThan(c, vals[0])
    if p.op == "le":
        return E.LessThanOrEqual(c, vals[0])
    if p.op == "gt":
        return E.GreaterThan(c, vals[0])
    if p.op == "ge":
        return E.GreaterThanOrEqual(c, vals[0])
    if p.op == "between":
        return E.And(E.GreaterThanOrEqual(c, vals[0]), E.LessThanOrEqual(c, vals[1]))
    if p.op == "in":
        return E.In(c, set(vals))
    if p.op == "starts_with":
        return E.StartsWith(c, vals[0])
    raise ValueError(p.op)


def scan_expression(predicates: Iterable[Predicate], types: dict[str, T.IcebergType]) -> E.BooleanExpression:
    expr: E.BooleanExpression = E.AlwaysTrue()
    for p in predicates:
        if p.column in types:
            expr = E.And(expr, to_iceberg_expression(p, types[p.column]))
    return expr
