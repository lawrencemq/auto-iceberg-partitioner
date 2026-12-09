"""Shadow verification (paper Section 3.7), adapted to Iceberg layouts.

1. File-level sampling: a uniform random sample of data files, read with pyiceberg.
2. Simulate the layout: group sampled rows by the candidate partition spec, order them
   within each partition the way an Iceberg writer would (linear ORDER BY or z-order),
   and cut the ordered rows into "shadow files" of the table's real file size (scaled by
   the sampling fraction).
3. Impute shadow-file statistics: min/max/null counts for every filtered column, not
   only the layout columns, because correlated columns prune too.
4. Trace replay (``replay.py``) of the workload's predicates against the shadow files.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from pyiceberg import types as T
from pyiceberg.expressions import AlwaysTrue

from . import values as V
from .metadata import FileSet, TableProfile
from .model import Layout
from .transforms import apply_transform


@dataclass
class Sample:
    columns: dict[str, np.ndarray]  # encoded arrays
    num_rows: int
    fraction: float  # sampled rows / table rows
    files_sampled: int

    @classmethod
    def from_table(
        cls,
        profile: TableProfile,
        columns: Sequence[str],
        max_bytes: float,
        max_rows: int,
        seed: int = 0,
        include_extremes: bool = True,
    ) -> "Sample":
        """Uniform file-level sample, plus (by default) the files holding each column's
        global min and max according to the manifests.

        File-level sampling of an ingestion-ordered table is a cluster sample: whole value
        ranges can be missing, and then shadow files claim to exclude values the table has
        (the paper's "spatially localized clusters" artifact). Including the extreme files
        keeps every column's sampled range equal to its true range.
        """
        from pyiceberg.io.pyarrow import ArrowScan

        table = profile.table
        rng = np.random.default_rng(seed)
        tasks = profile.tasks
        cols = [c for c in dict.fromkeys(columns) if c in profile.columns]
        chosen_set: set[int] = set(_extreme_files(profile, cols)) if include_extremes else set()
        acc = float(sum(tasks[i].file.file_size_in_bytes for i in chosen_set))
        for i in rng.permutation(len(tasks)):
            if acc >= max_bytes:
                break
            if int(i) in chosen_set:
                continue
            chosen_set.add(int(i))
            acc += tasks[i].file.file_size_in_bytes
        chosen_idx = sorted(chosen_set)  # keep ingestion order among sampled files
        chosen = [tasks[i] for i in chosen_idx]
        if not chosen or not cols:
            return cls({}, 0, 0.0, 0)
        names = [profile.columns[c].name for c in cols]
        schema = table.schema()
        proj = schema.select(*[schema.find_column_name(profile.columns[c].field_id) for c in cols])
        arrow = ArrowScan(table.metadata, table.io, proj, AlwaysTrue()).to_table(chosen)
        nrows = arrow.num_rows
        if nrows > max_rows:
            keep = np.sort(rng.choice(nrows, size=max_rows, replace=False))
            arrow = arrow.take(keep)
            nrows = max_rows
        encoded = {}
        for c, field_name in zip(cols, names):
            src = next(n for n in arrow.column_names if n.lower() == field_name)
            encoded[c] = V.encode_array(arrow.column(src), profile.columns[c].type)
        frac = nrows / profile.total_rows if profile.total_rows else 0.0
        return cls(encoded, nrows, frac, len(chosen))

    def ranks(self, column: str) -> tuple[np.ndarray, np.ndarray]:
        """Cached dense-rank codes and sorted uniques of a sampled column."""
        cache = self.__dict__.setdefault("_ranks", {})
        hit = cache.get(column)
        if hit is None:
            hit = cache[column] = V.factorize(self.columns[column])
        return hit

    @classmethod
    def from_arrays(cls, columns: dict[str, np.ndarray], fraction: float = 1.0) -> "Sample":
        n = len(next(iter(columns.values()))) if columns else 0
        return cls(columns, n, fraction, 0)


def _extreme_files(profile: TableProfile, columns: Sequence[str]) -> list[int]:
    out: list[int] = []
    for c in columns:
        lo, hi = profile.files.lo.get(c), profile.files.hi.get(c)
        if lo is None or len(lo) == 0:
            continue
        if lo.dtype == object:
            known_lo = [i for i, v in enumerate(lo) if v != V.STR_MIN]
            known_hi = [i for i, v in enumerate(hi) if v != V.STR_MAX]
            if known_lo:
                out.append(min(known_lo, key=lambda i: lo[i]))
            if known_hi:
                out.append(max(known_hi, key=lambda i: hi[i]))
        else:
            if np.isfinite(lo).any():
                out.append(int(np.argmin(np.where(np.isfinite(lo), lo, np.inf))))
            if np.isfinite(hi).any():
                out.append(int(np.argmax(np.where(np.isfinite(hi), hi, -np.inf))))
    return out


# --------------------------------------------------------------------------- ordering


def zorder_key(codes: Sequence[np.ndarray]) -> np.ndarray:
    """Interleave the bits of per-column dense ranks (rank-normalized z-order)."""
    k = len(codes)
    bits = max(1, min(63 // k, 21))
    scale = (1 << bits) - 1
    scaled = []
    for c in codes:
        top = max(int(c.max()), 1) if len(c) else 1
        scaled.append(np.round(c.astype(np.float64) / top * scale).astype(np.uint64))
    z = np.zeros(len(codes[0]), dtype=np.uint64)
    one = np.uint64(1)
    for b in range(bits - 1, -1, -1):
        sb = np.uint64(b)
        for s in scaled:
            z = (z << one) | ((s >> sb) & one)
    return z


def layout_order(
    layout: Layout,
    columns: dict[str, np.ndarray],
    types: dict[str, T.IcebergType],
    ranks: Callable[[str], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Row order an Iceberg writer would produce for ``layout``.

    Returns ``(order, group_id_in_order, partition_values_in_order)``. ``ranks`` may
    supply cached dense ranks per column.
    """
    rank = ranks or (lambda c: V.factorize(columns[c])[0])
    missing = [c for c in layout.columns if c not in columns]
    if missing:
        raise KeyError(f"layout columns missing from the sample: {missing}")
    n = len(next(iter(columns.values())))
    gid = np.zeros(n, dtype=np.int64)
    pvals: dict[str, np.ndarray] = {}
    for pf in layout.partition:
        v = apply_transform(pf.transform, columns[pf.column], types[pf.column])
        codes, uniq = V.factorize(v)
        gid = gid * (len(uniq) + 1) + codes
        gid = V.factorize(gid.astype(np.float64))[0]
        pvals[str(pf)] = v
    if layout.sort is not None:
        keys = [rank(c) for c in layout.sort.columns]
        if layout.sort.strategy == "zorder" and len(keys) > 1:
            order = np.lexsort((zorder_key(keys), gid))
        else:
            order = np.lexsort(tuple(reversed(keys)) + (gid,))
    else:
        order = np.argsort(gid, kind="stable")
    return order, gid[order], {k: v[order] for k, v in pvals.items()}


# --------------------------------------------------------------------------- simulation


@dataclass
class SimulationInfo:
    shadow_files: int
    sample_rows_per_file: int
    partitions: int
    low_density: bool  # shadow files hold fewer than min rows at the real file size


def simulate_layout(
    sample: Sample,
    layout: Layout,
    types: dict[str, T.IcebergType],
    rows_per_file: float,
    bytes_per_row: float,
    min_rows_per_file: int = 50,
) -> tuple[FileSet, SimulationInfo]:
    n = sample.num_rows
    cols = sample.columns
    order, gid, pvals = layout_order(layout, cols, types, ranks=lambda c: sample.ranks(c)[0])
    ideal = rows_per_file * sample.fraction
    per = max(1, int(round(ideal)))
    low_density = ideal < min_rows_per_file
    if low_density:
        per = max(per, min_rows_per_file)

    if n:
        bounds = np.flatnonzero(np.diff(gid)) + 1
        g_start = np.r_[0, bounds]
        g_end = np.r_[bounds, n]
        starts = np.concatenate([np.arange(s, e, per) for s, e in zip(g_start, g_end)])
    else:
        g_start = starts = np.zeros(0, dtype=np.int64)
    lengths = np.diff(np.r_[starts, n]).astype(np.float64)
    m = len(starts)

    real_rows = np.round(lengths / sample.fraction) if sample.fraction > 0 else lengths
    files = FileSet(rows=real_rows, bytes=real_rows * bytes_per_row, types=dict(types))
    for c, arr in cols.items():
        if m == 0:
            files.lo[c], files.hi[c] = FileSet.unknown_bounds(V.kind_of(types[c]), 0)
            files.nulls[c] = np.zeros(0, dtype=np.int64)
            continue
        if V.is_string_array(arr):
            codes, uniq = sample.ranks(c)
            codes = codes[order]
            nulls = codes == len(uniq)
            cf = codes.astype(np.float64)
            cf[nulls] = np.nan
            lo_c = np.fmin.reduceat(cf, starts)
            hi_c = np.fmax.reduceat(cf, starts)
            lo, hi = FileSet.unknown_bounds(V.STRING, m)
            ok = ~np.isnan(lo_c)
            lo[ok] = uniq[lo_c[ok].astype(np.int64)]
            hi[ok] = uniq[hi_c[ok].astype(np.int64)]
        else:
            a = arr[order]
            nulls = np.isnan(a)
            lo = np.fmin.reduceat(a, starts)
            hi = np.fmax.reduceat(a, starts)
            lo = np.where(np.isnan(lo), -np.inf, lo)
            hi = np.where(np.isnan(hi), np.inf, hi)
        files.lo[c], files.hi[c] = lo, hi
        null_count = np.add.reduceat(nulls.astype(np.int64), starts)
        # scale null counts so "all null" and "no nulls" stay exact
        scaled = np.minimum(np.ceil(null_count / max(sample.fraction, 1e-12)), real_rows)
        files.nulls[c] = np.where(null_count == lengths, real_rows, scaled).astype(np.int64)
    for pf in layout.partition:
        if pf.transform.startswith("bucket["):
            nb = int(pf.transform[len("bucket["):-1])
            vals = pvals[str(pf)][starts] if m else np.zeros(0)
            files.buckets[(pf.column, nb)] = np.nan_to_num(vals, nan=-1).astype(np.int64)
    info = SimulationInfo(m, per, len(g_start), bool(low_density))
    return files, info
