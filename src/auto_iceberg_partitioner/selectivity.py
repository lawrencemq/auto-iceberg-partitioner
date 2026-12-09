"""Selectivity estimation, sigma(q, column), for the heuristic stage.

The paper reads selectivities from the optimizer. Here there is no optimizer, so:

* :class:`SampleSelectivity` evaluates predicates exactly on sampled rows (the default
  whenever a verification sample is taken anyway);
* :class:`BoundsSelectivity` uses only manifest min/max/null counts, assuming values
  are uniform within each file's range. Cheap, but blind to skew.
"""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from . import values as V
from .metadata import FileSet
from .model import Predicate
from .predicates import row_mask
from .simulate import Sample


class SelectivityEstimator(Protocol):
    def selectivity(self, predicates: Sequence[Predicate]) -> float:
        """Fraction of rows matching all ``predicates`` (all on the same column)."""


class SampleSelectivity:
    def __init__(self, sample: Sample):
        self.sample = sample
        self._cache: dict[tuple, float] = {}

    def selectivity(self, predicates: Sequence[Predicate]) -> float:
        key = tuple(sorted(predicates, key=repr))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        col = predicates[0].column
        arr = self.sample.columns.get(col)
        if arr is None or len(arr) == 0:
            sel = 1.0
        else:
            m = np.ones(len(arr), dtype=bool)
            for p in predicates:
                m &= row_mask(p, arr)
            sel = float(m.mean())
        self._cache[key] = sel
        return sel

    def distinct(self, column: str) -> float | None:
        """Estimated table-level NDV of a sampled column."""
        arr = self.sample.columns.get(column)
        if arr is None or len(arr) == 0:
            return None
        _, uniq = V.factorize(arr)
        d = len(uniq)
        if d < 0.5 * len(arr) or self.sample.fraction >= 1.0:
            return float(d)  # saturated: most values already seen
        return float(min(d / max(self.sample.fraction, 1e-12), len(arr) / max(self.sample.fraction, 1e-12)))


def _str_num(s: str) -> float:
    b = s.encode("utf-8", "surrogatepass")[:7].ljust(7, b"\x00")
    return float(int.from_bytes(b, "big"))


class BoundsSelectivity:
    def __init__(self, files: FileSet):
        self.files = files
        self._cache: dict[tuple, float] = {}

    def _numeric_bounds(self, col: str) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.files.lo[col], self.files.hi[col]
        if lo.dtype == object:
            lo = np.array([_str_num(x) if x != V.STR_MIN else -np.inf for x in lo])
            hi = np.array([_str_num(x) if x != V.STR_MAX else np.inf for x in hi])
        return lo, hi

    def selectivity(self, predicates: Sequence[Predicate]) -> float:
        key = tuple(sorted(predicates, key=repr))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        sel = self._estimate(predicates)
        self._cache[key] = sel
        return sel

    def _estimate(self, predicates: Sequence[Predicate]) -> float:
        col = predicates[0].column
        f = self.files
        if col not in f.lo or len(f) == 0 or f.total_rows == 0:
            return 1.0
        t = f.types[col]
        is_str = V.kind_of(t) == V.STRING
        conv = _str_num if is_str else float
        integral = V.is_integral(t)
        rows = f.rows
        nulls = np.where(f.nulls[col] < 0, 0, f.nulls[col]).astype(np.float64)
        nonnull = np.clip(rows - nulls, 0, None)

        a, b = -np.inf, np.inf
        eqset: set | None = None
        want_null: bool | None = None
        for p in predicates:
            if p.op == "is_null":
                want_null = True
                continue
            if p.op == "not_null":
                want_null = False if want_null is None else want_null
                continue
            vals = [conv(v) for v in p.values if v is not None]
            if not vals:
                return 0.0
            if p.op in ("ge", "gt"):
                a = max(a, vals[0])
            elif p.op in ("le", "lt"):
                b = min(b, vals[0])
            elif p.op == "between":
                a, b = max(a, vals[0]), min(b, vals[1])
            elif p.op in ("eq", "in"):
                s = set(vals)
                eqset = s if eqset is None else eqset & s
            elif p.op == "starts_with":
                a = max(a, conv(p.values[0]))
                b = min(b, conv(p.values[0] + "\U0010ffff"))
        if want_null:
            if eqset is not None or np.isfinite(a) or np.isfinite(b):
                return 0.0
            return float(nulls.sum() / rows.sum())

        lo, hi = self._numeric_bounds(col)
        known = np.isfinite(lo) & np.isfinite(hi)
        width = hi - lo + (1.0 if integral else 0.0)
        if eqset is not None:
            vals = np.array(sorted(v for v in eqset if a <= v <= b))
            if len(vals) == 0:
                return 0.0
            inside = ((vals[None, :] >= lo[:, None]) & (vals[None, :] <= hi[:, None])).sum(axis=1)
            if integral:
                ndv = np.clip(width, 1, np.maximum(nonnull, 1))
            else:
                ndv = np.maximum(np.sqrt(np.maximum(nonnull, 1)), 1)
            frac = np.minimum(1.0, inside / ndv)
        else:
            hi_c = np.minimum(b, hi)
            lo_c = np.maximum(a, lo)
            overlap = np.clip(hi_c - lo_c + (1.0 if integral else 0.0), 0, None)
            with np.errstate(divide="ignore", invalid="ignore"):
                frac = np.where(width > 0, overlap / width, ((lo >= a) & (hi <= b)).astype(float))
            frac = np.clip(np.nan_to_num(frac, nan=1.0), 0, 1)
        frac = np.where(known, frac, 0.5)
        return float((nonnull * frac).sum() / rows.sum())
