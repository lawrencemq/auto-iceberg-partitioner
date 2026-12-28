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
import pyarrow as pa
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
    # Rows from uniformly chosen files (not the extreme files): an unbiased reference for
    # rank-space estimates. None means every row is uniform.
    uniform_rows: np.ndarray | None = None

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
        while any(pa.types.is_struct(f.type) for f in arrow.schema):
            arrow = arrow.flatten()  # struct children become "payload.user_id" columns
        nrows = arrow.num_rows
        counts = np.array([t.file.record_count for t in chosen], dtype=np.int64)
        extreme = set(_extreme_files(profile, cols)) if include_extremes else set()
        uniform = None
        if extreme and counts.sum() == nrows:
            uniform = np.repeat(np.array([i not in extreme for i in chosen_idx]), counts)
        if nrows > max_rows:
            keep = np.sort(rng.choice(nrows, size=max_rows, replace=False))
            arrow = arrow.take(keep)
            uniform = uniform[keep] if uniform is not None else None
            nrows = max_rows
        encoded = {}
        for c, field_name in zip(cols, names):
            src = next(n for n in arrow.column_names if n.lower() == field_name)
            encoded[c] = V.encode_array(arrow.column(src), profile.columns[c].type)
        frac = nrows / profile.total_rows if profile.total_rows else 0.0
        if uniform is not None and uniform.sum() < 2:
            uniform = None
        return cls(encoded, nrows, frac, len(chosen), uniform)

    def reference(self, values: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Sorted values of the uniformly sampled rows among ``valid`` (a rank-space reference)."""
        keep = valid if self.uniform_rows is None else valid & self.uniform_rows
        if keep.sum() < 2:
            keep = valid
        return np.sort(values[keep])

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


def _impute_extremes(
    sorted_values: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    m: np.ndarray,
    n: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Widen sampled per-file min/max toward what the file's ``n`` real rows would show.

    A shadow file holds ``m`` sampled rows standing for ``n`` real ones; the extremes of ``m``
    draws are less extreme than those of ``n``, which makes tail predicates (``amount >= 500``)
    look more selective than they are, most of all for small files. Working in the sample's
    global row-rank space, where values independent of the layout are uniform within a file,
    the file's sampled rank range ``[a, b]`` gives the support estimate
    ``[a - (b-a)/(m-1), b + (b-a)/(m-1)]``, and the expected extremes of ``n`` draws from it are
    at ``1/(n+1)`` and ``n/(n+1)`` of the support. Values tied across the file (a column the
    layout determines) have ``a == b`` and are left alone. Identity at ``n == m``.

    ``sorted_values`` must come from uniformly sampled rows only: the extreme files that
    extreme-aware sampling adds crowd the ends of rank space and would over-widen every file
    toward the table's true min and max. Widening never moves a bound past the reference's
    own range, so the true extremes stay in the files that hold them.
    """
    N = len(sorted_values)
    valid = ~np.isnan(lo) & (m >= 2) & (n > m)
    if N < 2 or not valid.any():
        return lo, hi

    def midrank(v):
        return (np.searchsorted(sorted_values, v, "left") + np.searchsorted(sorted_values, v, "right") - 1) / 2

    a = np.where(valid, midrank(np.where(valid, lo, sorted_values[0])), 0.0)
    b = np.where(valid, midrank(np.where(valid, hi, sorted_values[0])), 0.0)
    gap = np.where(valid, (b - a) / np.maximum(m - 1, 1), 0.0)
    s_lo, s_hi = a - gap, b + gap
    span = s_hi - s_lo
    new_lo = s_lo + span / (n + 1)
    new_hi = s_lo + span * n / (n + 1)
    lo_v = sorted_values[np.clip(np.round(new_lo), 0, N - 1).astype(np.int64)]
    hi_v = sorted_values[np.clip(np.round(new_hi), 0, N - 1).astype(np.int64)]
    widen = valid & (b > a)
    return np.where(widen, np.fmin(lo, lo_v), lo), np.where(widen, np.fmax(hi, hi_v), hi)


def simulate_layout(
    sample: Sample,
    layout: Layout,
    types: dict[str, T.IcebergType],
    rows_per_file: float,
    bytes_per_row: float,
    min_rows_per_file: int = 50,
    rows_per_row_group: float | None = None,
    min_rows_per_row_group: int = 20,
) -> tuple[FileSet, SimulationInfo]:
    """Shadow files of ``layout`` cut from the sample. With ``rows_per_row_group``, each file
    is also cut into row groups of that many (real) rows, with their own statistics; a row
    group holds at least ``min_rows_per_row_group`` sampled rows, so a sparse sample gets
    fewer, larger row groups (less pruning credited, never more)."""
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
    partition_sources = {pf.column for pf in layout.partition}
    _set_bounds(files, sample, order, starts, lengths, real_rows, types, partition_sources)
    for pf in layout.partition:
        files.partitioned[pf.column] = np.ones(m, dtype=bool)
        files.partition_transforms[(pf.column, pf.transform)] = np.ones(m, dtype=bool)
        if pf.transform.startswith("bucket["):
            nb = int(pf.transform[len("bucket["):-1])
            vals = pvals[str(pf)][starts] if m else np.zeros(0)
            files.buckets[(pf.column, nb)] = np.nan_to_num(vals, nan=-1).astype(np.int64)
    if rows_per_row_group and m:
        from .rowgroups import RowGroups, inherit

        per_rg = max(int(round(rows_per_row_group * sample.fraction)), min_rows_per_row_group)
        rg_starts = np.concatenate([np.arange(s, s + int(L), per_rg) for s, L in zip(starts, lengths)])
        # fold a short tail into the row group before it, as a writer's last group is
        ends = np.r_[starts[1:], n]
        parent = np.searchsorted(starts, rg_starts, "right") - 1
        tail = (ends[parent] - rg_starts < per_rg // 2) & (rg_starts != starts[parent])
        rg_starts, parent = rg_starts[~tail], parent[~tail]
        rg_len = np.diff(np.r_[rg_starts, n]).astype(np.float64)
        rg_rows = np.round(rg_len / sample.fraction) if sample.fraction > 0 else rg_len
        stats = inherit(files, parent)
        stats.rows, stats.bytes = rg_rows, rg_rows * bytes_per_row
        _set_bounds(stats, sample, order, rg_starts, rg_len, rg_rows, types, partition_sources)
        files.row_groups = RowGroups(parent, stats, m)
    # Sparse also when partitions cut files short of the target (many small partitions).
    low_density = low_density or (m > 0 and float(np.median(lengths)) < min_rows_per_file)
    info = SimulationInfo(m, per, len(g_start), bool(low_density))
    return files, info


def _set_bounds(files: FileSet, sample: Sample, order: np.ndarray, starts: np.ndarray,
                lengths: np.ndarray, real_rows: np.ndarray, types: dict[str, T.IcebergType],
                partition_sources: set[str]) -> None:
    """Min/max/null counts of the sample rows ``order[starts[k]:starts[k]+lengths[k]]`` per
    unit (file or row group), widened toward what the unit's real rows would show."""
    cols = sample.columns
    m = len(starts)
    impute = 0 < sample.fraction < 1 and m > 0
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
            if impute and c not in partition_sources:
                nn = np.add.reduceat((~nulls).astype(np.int64), starts)
                all_codes = sample.ranks(c)[0]
                ref = sample.reference(all_codes, all_codes != len(uniq)).astype(np.float64)
                lo_c, hi_c = _impute_extremes(ref, lo_c, hi_c, nn, nn / sample.fraction)
            lo[ok] = uniq[lo_c[ok].astype(np.int64)]
            hi[ok] = uniq[hi_c[ok].astype(np.int64)]
        else:
            a = arr[order]
            nulls = np.isnan(a)
            lo = np.fmin.reduceat(a, starts)
            hi = np.fmax.reduceat(a, starts)
            if impute and c not in partition_sources:
                nn = np.add.reduceat((~nulls).astype(np.int64), starts)
                ref = sample.reference(arr, ~np.isnan(arr))
                lo, hi = _impute_extremes(ref, lo, hi, nn, nn / sample.fraction)
            lo = np.where(np.isnan(lo), -np.inf, lo)
            hi = np.where(np.isnan(hi), np.inf, hi)
        files.lo[c], files.hi[c] = lo, hi
        null_count = np.add.reduceat(nulls.astype(np.int64), starts)
        # scale null counts so "all null" and "no nulls" stay exact
        scaled = np.minimum(np.ceil(null_count / max(sample.fraction, 1e-12)), real_rows)
        files.nulls[c] = np.where(null_count == lengths, real_rows, scaled).astype(np.int64)
