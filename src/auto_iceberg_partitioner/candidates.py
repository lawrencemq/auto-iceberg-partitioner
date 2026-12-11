"""Heuristic candidate identification and ranking (paper Sections 3.3 and 3.4).

Per scan q and column c we need sigma(q, c), the selectivity of q's predicates on c. A
layout's estimated benefit is Eq. 2 generalized to Iceberg layouts::

    B(L) = sum_q w_q * (1 - sigma_L(q)) * ColProj(q)

where sigma_L(q) combines the selectivities of the layout columns that can prune q with
the paper's exponential backoff ``prod_k sigma_k ** (1/k)`` (most selective first),
floored by the layout's granularity (you cannot skip more than all-but-one file, and a
z-order over k columns resolves each column only to about ``files ** (1/k)`` ranges).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from pyiceberg import types as T

from . import values as V
from .config import AdvisorConfig
from .metadata import TableProfile
from .model import POINT_OPS, Layout, PartitionFieldSpec, SortSpec, unique_layouts
from .selectivity import SampleSelectivity, SelectivityEstimator
from .transforms import apply_transform, transform_prunes, transform_supports
from .workload import Workload


@dataclass
class WorkloadStats:
    sigmas: list[dict[str, float]]  # per scan: column -> sigma(q, column)
    ops: list[dict[str, frozenset[str]]]  # per scan: column -> predicate ops
    colprojs: np.ndarray
    weights: np.ndarray

    @property
    def total_weight(self) -> float:
        return float(self.weights.sum())

    def max_benefit(self) -> float:
        """Benefit if every filtered scan skipped everything but its matching rows."""
        out = 0.0
        for sig, cp, w in zip(self.sigmas, self.colprojs, self.weights):
            if sig:
                out += w * (1.0 - min(sig.values())) * cp
        return out


def workload_stats(workload: Workload, estimator: SelectivityEstimator, profile: TableProfile) -> WorkloadStats:
    sigmas, ops = [], []
    for scan in workload.scans:
        by_col: dict[str, list] = {}
        for p in scan.predicates:
            if p.column in profile.columns:
                by_col.setdefault(p.column, []).append(p)
        sigmas.append({c: estimator.selectivity(ps) for c, ps in by_col.items()})
        ops.append({c: frozenset(p.op for p in ps) for c, ps in by_col.items()})
    colprojs = np.array([profile.colproj(s) for s in workload.scans], dtype=np.float64)
    weights = np.array([s.weight for s in workload.scans], dtype=np.float64)
    return WorkloadStats(sigmas, ops, colprojs, weights)


@dataclass
class ColumnScore:
    column: str
    frequency: float
    benefit: float  # Eq. 2 for the single-column key


def score_columns(ws: WorkloadStats, config: AdvisorConfig) -> list[ColumnScore]:
    """Two-phase column scoring: frequency filter, then Eq. 2."""
    total = ws.total_weight or 1.0
    freq: dict[str, float] = {}
    ben: dict[str, float] = {}
    for sig, cp, w in zip(ws.sigmas, ws.colprojs, ws.weights):
        for c, s in sig.items():
            freq[c] = freq.get(c, 0.0) + w
            ben[c] = ben.get(c, 0.0) + w * (1.0 - s) * cp
    scores = [
        ColumnScore(c, freq[c] / total, ben[c])
        for c in freq
        if freq[c] / total >= config.min_predicate_frequency and ben[c] > 0
    ]
    return sorted(scores, key=lambda s: -s.benefit)


# --------------------------------------------------------------------------- generation


def _nice(x: float) -> int:
    if x <= 1:
        return 1
    e = 10 ** math.floor(math.log10(x))
    for m in (1, 2, 5, 10):
        if m * e >= x:
            return int(m * e)
    return int(10 * e)  # pragma: no cover


def fmt_bytes(b: float) -> str:
    for unit, k in (("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if b >= k:
            return f"{b / k:,.1f} {unit}"
    return f"{b:,.0f} B"


@dataclass
class PartitionSizing:
    """Expected data files of a partition spec once compacted to the target file size.

    Each partition of ``b`` bytes becomes ``floor(b / target)`` files, plus one if the
    remainder exceeds 75% of the target, of equal size (how Iceberg's rewrite balances its
    output files). Shares are over the whole table.
    """

    partitions: float
    files: float
    target_file_bytes: float
    min_file_bytes: float
    healthy_bytes_share: float  # bytes in files >= min_file_bytes
    small_file_share: float  # files < min_file_bytes, by count
    median_file_bytes: float
    estimated_from: str  # "sample" or "bounds"

    def acceptable(self, config: AdvisorConfig) -> bool:
        return (self.healthy_bytes_share >= config.min_healthy_bytes_share
                and self.small_file_share <= config.max_small_file_share)

    def reason(self, config: AdvisorConfig) -> str:
        small = fmt_bytes(self.min_file_bytes)
        if self.healthy_bytes_share < config.min_healthy_bytes_share:
            return (f"{1 - self.healthy_bytes_share:.0%} of bytes would sit in files under {small} "
                    f"(allowed {1 - config.min_healthy_bytes_share:.0%}); median file "
                    f"{fmt_bytes(self.median_file_bytes)}")
        if self.small_file_share > config.max_small_file_share:
            return (f"{self.small_file_share:.0%} of files would be under {small} "
                    f"(median file {fmt_bytes(self.median_file_bytes)})")
        return "ok"

    def describe(self) -> str:
        return (f"~{self.partitions:,.0f} partitions, ~{self.files:,.0f} files of target "
                f"{fmt_bytes(self.target_file_bytes)}, median {fmt_bytes(self.median_file_bytes)}, "
                f"{self.healthy_bytes_share:.0%} of bytes in files >= {fmt_bytes(self.min_file_bytes)}")


def size_partitions(
    partition_bytes: np.ndarray, target_file_bytes: float, min_file_bytes: float, source: str
) -> PartitionSizing:
    b = np.asarray(partition_bytes, dtype=np.float64)
    b = b[b > 0]
    total = float(b.sum())
    if total <= 0:
        return PartitionSizing(0, 0, target_file_bytes, min_file_bytes, 0.0, 1.0, 0.0, source)
    # Iceberg's rewrite (SizeBasedFileRewriter.numOutputFiles): whole target-size files, plus
    # one more only if the remainder exceeds 75% of the target; otherwise the remainder is
    # spread over the others (files up to ~1.75x target). Then sizes are balanced.
    tgt = max(target_file_bytes, 1.0)
    n = np.floor(b / tgt)
    n = np.where(b - n * tgt > 0.75 * tgt, n + 1, n)
    n = np.maximum(1.0, n)
    size = b / n
    healthy = size >= min_file_bytes
    order = np.argsort(size)
    cum = np.cumsum(n[order])
    median = float(size[order][np.searchsorted(cum, cum[-1] / 2.0)])
    return PartitionSizing(
        partitions=float(len(b)), files=float(n.sum()), target_file_bytes=float(target_file_bytes),
        min_file_bytes=float(min_file_bytes), healthy_bytes_share=float(b[healthy].sum() / total),
        small_file_share=float(n[~healthy].sum() / n.sum()), median_file_bytes=median,
        estimated_from=source,
    )


def partition_bytes(
    transform: str, column: str, t: T.IcebergType, profile: TableProfile, estimator,
) -> tuple[np.ndarray, str] | None:
    """Estimated on-disk bytes of each partition of ``transform(column)``.

    From the sample when there is one: each sampled row stands for ``1 / fraction`` rows.
    Partitions too rare to be sampled are missing, which only hides tiny partitions; when
    most sampled partitions are singletons the count is scaled up the same way as
    :func:`_count_partitions`. Without a sample, partitions are taken as equal-sized.
    """
    total = float(profile.total_bytes)
    if isinstance(estimator, SampleSelectivity):
        arr = estimator.sample.columns.get(column)
        if arr is not None and len(arr):
            codes, uniq = V.factorize(apply_transform(transform, arr, t))
            counts = np.bincount(codes).astype(np.float64)
            counts = counts[counts > 0]
            frac = estimator.sample.fraction
            if frac < 1.0 and len(uniq) >= 0.5 * len(arr):
                # mostly singletons: the table has ~1/frac times more, equally tiny partitions
                counts = np.full(int(round(len(uniq) / frac)), counts.sum() / round(len(uniq) / frac))
            return counts / counts.sum() * total, "sample"
    p = _count_partitions(transform, column, t, profile, estimator)
    if p is None or p < 1:
        return None
    return np.full(int(max(1, round(p))), total / round(max(1, p))), "bounds"


@dataclass
class PartitionCandidate:
    field: PartitionFieldSpec
    partitions: float  # estimated number of partitions
    sizing: PartitionSizing | None = None


@dataclass
class PartitionRejection:
    field: PartitionFieldSpec
    sizing: PartitionSizing
    reason: str


def _count_partitions(
    transform: str, column: str, t: T.IcebergType, profile: TableProfile, estimator
) -> float | None:
    """Estimated partition count: from sampled values when available, else from bounds."""
    if isinstance(estimator, SampleSelectivity):
        arr = estimator.sample.columns.get(column)
        if arr is not None and len(arr):
            v = apply_transform(transform, arr, t)
            _, uniq = V.factorize(v)
            d = float(len(uniq))
            if d >= 0.5 * len(arr) and estimator.sample.fraction < 1.0:
                d = d / estimator.sample.fraction
            return d
    lo, hi = profile.files.lo[column], profile.files.hi[column]
    if lo.dtype == object or len(lo) == 0:
        return None
    flo, fhi = lo[np.isfinite(lo)], hi[np.isfinite(hi)]
    if not len(flo) or not len(fhi):
        return None
    span = float(fhi.max() - flo.min())
    per_day = 86_400_000_000 if V.is_timestamp(t) else 1
    name = transform.split("[")[0]
    period = {"day": per_day, "hour": per_day / 24, "month": per_day * 30.4, "year": per_day * 365.25}
    if name in period:
        return max(1.0, span / period[name] + 1)
    if name == "bucket":
        return float(transform[len("bucket["):-1])
    if name == "truncate":
        return max(1.0, span / float(transform[len("truncate["):-1]) + 1)
    return None


def partition_candidates(
    scores: list[ColumnScore],
    ws: WorkloadStats,
    profile: TableProfile,
    estimator,
    config: AdvisorConfig,
    rows_per_file: float,
    rejected: list[PartitionRejection] | None = None,
) -> list[PartitionCandidate]:
    """Partition fields worth considering, each checked against the file-size guardrails.

    A spec is kept only if, compacted to the target file size (the table's target clamped to
    [min_file_bytes / 0.75, max_file_bytes]), at least ``min_healthy_bytes_share`` of the bytes sit
    in files of ``min_file_bytes`` or more and at most ``max_small_file_share`` of the files
    are smaller. Rejected fields are appended to ``rejected`` with the reason.
    """
    min_file = config.effective_min_file_bytes
    target = config.target_file_bytes(profile.full_file_bytes(rows_per_file))
    if min_file <= 0 or profile.total_bytes <= 0:
        return []
    max_p = min(config.max_partitions, profile.total_bytes / min_file)
    if max_p < 2:
        return []  # the whole table fits in one healthy file: nothing to partition
    out: list[PartitionCandidate] = []

    def consider(field: PartitionFieldSpec) -> bool:
        t = profile.types[field.column]
        if not transform_supports(field.transform, t):
            return False
        est = partition_bytes(field.transform, field.column, t, profile, estimator)
        if est is None:
            return False
        pbytes, source = est
        if len(pbytes) < 2:
            return False
        sizing = size_partitions(pbytes, target, min_file, source)
        if sizing.partitions > config.max_partitions or not sizing.acceptable(config):
            if rejected is not None:
                why = (f"{sizing.partitions:,.0f} partitions (max {config.max_partitions:,})"
                       if sizing.partitions > config.max_partitions else sizing.reason(config))
                rejected.append(PartitionRejection(field, sizing, why))
            return False
        out.append(PartitionCandidate(field, sizing.partitions, sizing))
        return True

    for cs in scores[: config.top_single_columns]:
        c = cs.column
        t = profile.types[c]
        col_ops = [o[c] for o in ws.ops if c in o]
        point_share = sum(1 for o in col_ops if o <= POINT_OPS) / max(1, len(col_ops))
        if V.is_temporal(t):
            grains = ["hour", "day", "month", "year"] if V.is_timestamp(t) else ["day", "month", "year"]
            accepted = 0
            for g in grains:  # finest grain whose files are healthy, plus one coarser
                if consider(PartitionFieldSpec(c, g)):
                    accepted += 1
                    if accepted == 2:
                        break
            continue
        ndv = estimator.distinct(c) if isinstance(estimator, SampleSelectivity) else None
        if ndv is not None and 2 <= ndv <= max_p:
            if consider(PartitionFieldSpec(c, "identity")):
                continue
        if point_share >= 0.5:
            n = 2 ** int(math.floor(math.log2(max(2.0, min(max_p, config.max_buckets)))))
            while n >= 2 and not consider(PartitionFieldSpec(c, f"bucket[{n}]")):
                n //= 4  # fewer, larger buckets until files are healthy
        elif isinstance(t, (T.IntegerType, T.LongType)):
            lo, hi = profile.files.lo[c], profile.files.hi[c]
            if len(lo) and np.isfinite(lo).any() and np.isfinite(hi).any():
                span = float(hi[np.isfinite(hi)].max() - lo[np.isfinite(lo)].min())
                width = _nice(span * target / profile.total_bytes)
                for _ in range(3):  # widen until files are healthy
                    if consider(PartitionFieldSpec(c, f"truncate[{width}]")):
                        break
                    width = _nice(width * 2.5)
    return out


def sort_candidates(scores: list[ColumnScore], config: AdvisorConfig) -> list[SortSpec]:
    cols = [s.column for s in scores[: config.top_single_columns]]
    out: list[SortSpec] = []
    for r in range(1, min(config.max_key_columns, len(cols)) + 1):
        for combo in itertools.combinations(cols, r):  # keeps benefit order
            out.append(SortSpec(combo, "linear"))
            if r > 1 and config.include_zorder:
                out.append(SortSpec(combo, "zorder"))
    return out


def generate_layouts(
    parts: list[PartitionCandidate], sorts: list[SortSpec], config: AdvisorConfig
) -> list[Layout]:
    layouts: list[Layout] = []
    part_opts: list[PartitionCandidate | None] = [None] + (parts if config.include_partitioning else [])
    for pc in part_opts:
        sort_opts: list[SortSpec | None] = [None] + list(sorts)
        for s in sort_opts:
            if pc is not None and s is not None and pc.field.transform == "identity":
                rest = tuple(c for c in s.columns if c != pc.field.column)
                s = SortSpec(rest, s.strategy if len(rest) > 1 else "linear") if rest else None
            layout = Layout((pc.field,) if pc else (), s)
            if not layout.is_trivial:
                layouts.append(layout)
    return unique_layouts(layouts)


# --------------------------------------------------------------------------- heuristic benefit


@dataclass
class HeuristicContext:
    ws: WorkloadStats
    files_estimate: float
    partitions: dict[str, float] = field(default_factory=dict)  # str(field) -> count


def combined_selectivity(sigmas: Iterable[float]) -> float:
    """Paper's exponential backoff: prod_k sigma_k ** (1/k), most selective first."""
    out = 1.0
    for k, s in enumerate(sorted(sigmas), start=1):
        out *= max(s, 0.0) ** (1.0 / k)
    return out


def heuristic_benefit(layout: Layout, ctx: HeuristicContext) -> float:
    ws = ctx.ws
    nfiles = max(ctx.files_estimate, 1.0)
    total = 0.0
    for sig, ops, cp, w in zip(ws.sigmas, ws.ops, ws.colprojs, ws.weights):
        if not sig:
            continue
        parts: list[float] = []
        used: set[str] = set()
        for pf in layout.partition:
            c = pf.column
            if c in sig and transform_prunes(pf.transform, ops[c]):
                parts.append(max(sig[c], 1.0 / max(ctx.partitions.get(str(pf), 2.0), 1.0)))
                used.add(c)
        s = layout.sort
        if s is not None:
            if s.strategy == "zorder" and len(s.columns) > 1:
                floor = nfiles ** (-1.0 / len(s.columns))
                for c in s.columns:
                    if c in sig and c not in used:
                        parts.append(max(sig[c], floor))
                        used.add(c)
            else:
                for c in s.columns:
                    if c not in sig:
                        break
                    if c not in used:
                        parts.append(sig[c])
                        used.add(c)
                    if not ops[c] <= POINT_OPS:
                        break  # after a range on c, later sort columns are scattered
        if not parts:
            continue
        sel = max(combined_selectivity(parts), 1.0 / nfiles)
        total += w * (1.0 - sel) * cp
    return total
