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
from typing import Iterable, Sequence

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
    dynamic: list[frozenset[str]] = field(default_factory=list)  # per scan: join-filter columns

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
    dynamic = [frozenset(getattr(s, "dynamic_columns", ()) or ()) for s in workload.scans]
    return WorkloadStats(sigmas, ops, colprojs, weights, dynamic)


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


def spec_partition_bytes(
    fields: Sequence[PartitionFieldSpec], profile: TableProfile, estimator,
) -> tuple[np.ndarray, str] | None:
    """Estimated on-disk bytes of each partition of a (possibly multi-field) spec.

    One field: :func:`partition_bytes`. Several: from the sample's *joint* distribution of the
    transformed values (correlated columns make fewer, larger partitions than the product of
    their counts); without a sample, the product of the per-field counts, equal-sized.
    """
    if len(fields) == 1:
        f = fields[0]
        return partition_bytes(f.transform, f.column, profile.types[f.column], profile, estimator)
    total = float(profile.total_bytes)
    if isinstance(estimator, SampleSelectivity):
        arrs = [estimator.sample.columns.get(f.column) for f in fields]
        if all(a is not None and len(a) for a in arrs):
            gid = np.zeros(len(arrs[0]), dtype=np.int64)
            for f, a in zip(fields, arrs):
                codes, uniq = V.factorize(apply_transform(f.transform, a, profile.types[f.column]))
                gid = V.factorize((gid * (len(uniq) + 1) + codes).astype(np.float64))[0]
            counts = np.bincount(gid).astype(np.float64)
            counts = counts[counts > 0]
            frac = estimator.sample.fraction
            if frac < 1.0 and len(counts) >= 0.5 * len(gid):
                n = int(round(len(counts) / frac))
                counts = np.full(n, counts.sum() / n)
            return counts / counts.sum() * total, "sample"
    n = 1.0
    for f in fields:
        p = _count_partitions(f.transform, f.column, profile.types[f.column], profile, estimator)
        if p is None or p < 1:
            return None
        n *= round(p)
    n = int(max(1, n))
    return np.full(n, total / n), "bounds"


def spec_str(fields: Sequence[PartitionFieldSpec]) -> str:
    return ", ".join(str(f) for f in fields)


@dataclass
class PartitionCandidate:
    fields: tuple[PartitionFieldSpec, ...]
    partitions: float  # estimated number of partitions of the whole spec
    sizing: PartitionSizing | None = None
    field_partitions: dict[str, float] = field(default_factory=dict)  # str(field) -> count

    @property
    def key(self) -> str:
        return spec_str(self.fields)


@dataclass
class PartitionRejection:
    fields: tuple[PartitionFieldSpec, ...]
    sizing: PartitionSizing
    reason: str

    @property
    def field(self) -> str:
        """The rejected spec, e.g. ``hour(event_ts)`` or ``day(event_ts), store_id``."""
        return spec_str(self.fields)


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

    def sized(fields: tuple[PartitionFieldSpec, ...]) -> PartitionSizing | None:
        for f in fields:
            if not transform_supports(f.transform, profile.types[f.column]):
                return None
        est = spec_partition_bytes(fields, profile, estimator)
        if est is None or len(est[0]) < 2:
            return None
        return size_partitions(est[0], target, min_file, est[1])

    def healthy(sizing: PartitionSizing) -> bool:
        return sizing.partitions <= config.max_partitions and sizing.acceptable(config)

    def why(sizing: PartitionSizing) -> str:
        if sizing.partitions > config.max_partitions:
            return f"{sizing.partitions:,.0f} partitions (max {config.max_partitions:,})"
        return sizing.reason(config)

    def field_count(f: PartitionFieldSpec) -> float:
        p = _count_partitions(f.transform, f.column, profile.types[f.column], profile, estimator)
        return float(p) if p else 2.0

    def accept(fields: tuple[PartitionFieldSpec, ...], sizing: PartitionSizing) -> None:
        out.append(PartitionCandidate(fields, sizing.partitions, sizing,
                                      {str(f): field_count(f) for f in fields}))

    def consider(field: PartitionFieldSpec) -> bool:
        sizing = sized((field,))
        if sizing is None:
            return False
        if not healthy(sizing):
            if rejected is not None:
                rejected.append(PartitionRejection((field,), sizing, why(sizing)))
            return False
        accept((field,), sizing)
        return True

    # Per column: the fields healthy on their own, finest first, plus coarser variants to try
    # when a pair of them is too fine.
    ladders: dict[str, list[PartitionFieldSpec]] = {}
    for cs in scores[: config.top_single_columns]:
        c = cs.column
        t = profile.types[c]
        col_ops = [o[c] for o in ws.ops if c in o]
        point_share = sum(1 for o in col_ops if o <= POINT_OPS) / max(1, len(col_ops))
        ok: list[PartitionFieldSpec] = []
        if V.is_temporal(t):
            grains = ["hour", "day", "month", "year"] if V.is_timestamp(t) else ["day", "month", "year"]
            for g in grains:  # finest grain whose files are healthy, plus one coarser
                f = PartitionFieldSpec(c, g)
                if consider(f):
                    ok.append(f)
                    if len(ok) == 2:
                        break
            if ok:
                coarser = grains[grains.index(ok[-1].transform) + 1:]
                ladders[c] = ok + [PartitionFieldSpec(c, g) for g in coarser]
            continue
        ndv = estimator.distinct(c) if isinstance(estimator, SampleSelectivity) else None
        if ndv is not None and 2 <= ndv <= max_p:
            f = PartitionFieldSpec(c, "identity")
            if consider(f):
                ladders[c] = [f]
                continue
        if point_share >= 0.5:
            n = 2 ** int(math.floor(math.log2(max(2.0, min(max_p, config.max_buckets)))))
            while n >= 2 and not consider(PartitionFieldSpec(c, f"bucket[{n}]")):
                n //= 4  # fewer, larger buckets until files are healthy
            if n >= 2:
                ladders[c] = [PartitionFieldSpec(c, f"bucket[{m}]")
                              for m in (n >> k for k in range(0, 12, 2)) if m >= 2]
        elif isinstance(t, T.StringType):
            # truncate[L]: partitions by prefix, for LIKE 'p%' and range filters. Finest healthy
            # prefix length wins; each shorter one is a coarser fallback for pairing.
            lengths = [8, 6, 4, 3, 2, 1]
            for k, L in enumerate(lengths):
                if consider(PartitionFieldSpec(c, f"truncate[{L}]")):
                    ladders[c] = [PartitionFieldSpec(c, f"truncate[{m}]") for m in lengths[k:]]
                    break
        elif isinstance(t, T.DecimalType):
            # truncate[w] on the unscaled value (Iceberg's definition): width ~ one target file.
            lo, hi = profile.files.lo[c], profile.files.hi[c]
            if len(lo) and np.isfinite(lo).any() and np.isfinite(hi).any():
                span = float(hi[np.isfinite(hi)].max() - lo[np.isfinite(lo)].min())
                unscaled = _nice(span * target / profile.total_bytes * 10**t.scale)
                for _ in range(3):
                    if consider(PartitionFieldSpec(c, f"truncate[{unscaled}]")):
                        ladders[c] = [PartitionFieldSpec(c, f"truncate[{w}]")
                                      for w in (unscaled, _nice(unscaled * 2.5), _nice(unscaled * 6.25))]
                        break
                    unscaled = _nice(unscaled * 2.5)
        elif isinstance(t, (T.IntegerType, T.LongType)):
            lo, hi = profile.files.lo[c], profile.files.hi[c]
            if len(lo) and np.isfinite(lo).any() and np.isfinite(hi).any():
                span = float(hi[np.isfinite(hi)].max() - lo[np.isfinite(lo)].min())
                width = _nice(span * target / profile.total_bytes)
                for _ in range(3):  # widen until files are healthy
                    if consider(PartitionFieldSpec(c, f"truncate[{width}]")):
                        ladders[c] = [PartitionFieldSpec(c, f"truncate[{w}]")
                                      for w in (width, _nice(width * 2.5), _nice(width * 6.25))]
                        break
                    width = _nice(width * 2.5)

    if config.max_partition_fields >= 2:
        specs = _pair_candidates(ladders, scores, profile, config, sized, healthy, why, accept, rejected)
        budget = config.max_multi_field_specs
        for _k in range(3, config.max_partition_fields + 1):
            if budget <= 0 or not specs:
                break
            specs = _extend_specs(specs, ladders, scores, sized, healthy, why, accept, rejected, budget)
            budget -= len(specs)
    return out


def _pair_candidates(ladders, scores, profile, config, sized, healthy, why, accept, rejected) -> list:
    """Two-field specs from columns that partition well on their own.

    A second field only splits partitions further, so a field that is too fine alone is
    never paired. For each column pair, walk both ladders from fine to coarse and keep the
    first healthy combinations (at most ``pairs_per_column_pair``), temporal field first.
    """
    cols = [s.column for s in scores if s.column in ladders]
    made = 0
    alone: dict[str, float] = {}
    accepted: list[tuple] = []

    def splits_further(spec, sizing) -> bool:
        """A pair must cut the data finer than its finest field alone (``year`` over a
        single year adds nothing to ``store_id``)."""
        for f in spec:
            if str(f) not in alone:
                s = sized((f,))
                alone[str(f)] = s.partitions if s is not None else 1.0
        return sizing.partitions > 1.05 * max(alone[str(f)] for f in spec)

    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if made >= config.max_multi_field_specs:
                return accepted
            first, second = (b, a) if (V.is_temporal(profile.types[b])
                                      and not V.is_temporal(profile.types[a])) else (a, b)
            found = 0
            first_failure = None  # the finest pair that was too fine: reported in explain()
            for fa in ladders[first]:
                for fb in ladders[second]:
                    spec = (fa, fb)
                    sizing = sized(spec)
                    if sizing is None or not splits_further(spec, sizing):
                        continue
                    if healthy(sizing):
                        accept(spec, sizing)
                        accepted.append((spec, sizing))
                        found += 1
                        made += 1
                        break  # coarser second fields only lose pruning
                    if first_failure is None:
                        first_failure = (spec, sizing)
                if found >= config.pairs_per_column_pair:
                    break
            if first_failure is not None and rejected is not None:
                spec, sizing = first_failure
                rejected.append(PartitionRejection(spec, sizing, why(sizing)))
    return accepted


def _extend_specs(parents, ladders, scores, sized, healthy, why, accept, rejected, budget) -> list:
    """One more field on each accepted (k-1)-field spec, from a column it does not use yet.

    The field is the finest of that column's healthy fields for which the joint partitions
    still pass the file-size check, and it must split the parent's partitions further. At
    most ``budget`` specs; each column set once.
    """
    out: list[tuple] = []
    seen: set[frozenset] = set()
    order = [s.column for s in scores if s.column in ladders]
    for parent, psizing in parents:
        used = {f.column for f in parent}
        for c in order:
            if c in used or len(out) >= budget:
                continue
            key = frozenset(used | {c})
            if key in seen:
                continue
            seen.add(key)
            first_failure = None
            for f in ladders[c]:
                spec = (*parent, f)
                sizing = sized(spec)
                if sizing is None or sizing.partitions <= 1.05 * psizing.partitions:
                    continue
                if healthy(sizing):
                    accept(spec, sizing)
                    out.append((spec, sizing))
                    break
                if first_failure is None:
                    first_failure = (spec, sizing)
            else:
                if first_failure is not None and rejected is not None:
                    rejected.append(PartitionRejection(first_failure[0], first_failure[1], why(first_failure[1])))
    return out


def sort_candidates(scores: list[ColumnScore], config: AdvisorConfig) -> list[SortSpec]:
    cols = [s.column for s in scores[: config.top_single_columns]]
    out: list[SortSpec] = []
    for r in range(1, min(config.max_key_columns, len(cols)) + 1):
        for combo in itertools.combinations(cols, r):  # keeps benefit order
            out.append(SortSpec(combo, "linear"))
            # Iceberg's z-order rewrite cannot address struct fields (Spark fails with
            # FIELD_NOT_FOUND), so nested columns get linear sorts only.
            if r > 1 and config.include_zorder and not any("." in c for c in combo):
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
            if pc is not None and s is not None:
                fixed = {f.column for f in pc.fields if f.transform == "identity"}
                rest = tuple(c for c in s.columns if c not in fixed)
                if rest != s.columns:
                    s = SortSpec(rest, s.strategy if len(rest) > 1 else "linear") if rest else None
            layout = Layout(pc.fields if pc else (), s)
            if not layout.is_trivial:
                layouts.append(layout)
    return unique_layouts(layouts)


# --------------------------------------------------------------------------- heuristic benefit


@dataclass
class HeuristicContext:
    ws: WorkloadStats
    files_estimate: float
    partitions: dict[str, float] = field(default_factory=dict)  # str(field) -> count
    # "partition": join (dynamic) filters prune by partition values only (Spark), so sorting
    # on a join key earns nothing for that scan. "stats": file statistics prune them too.
    dynamic_filter_scope: str = "stats"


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
    dyn_of = ws.dynamic if len(ws.dynamic) == len(ws.sigmas) else [frozenset()] * len(ws.sigmas)
    for sig, ops, cp, w, dyn in zip(ws.sigmas, ws.ops, ws.colprojs, ws.weights, dyn_of):
        if not sig:
            continue
        def sortable(c: str, dyn: frozenset[str] = dyn) -> bool:
            return ctx.dynamic_filter_scope != "partition" or c not in dyn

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
                    if c in sig and c not in used and sortable(c):
                        parts.append(max(sig[c], floor))
                        used.add(c)
            else:
                for c in s.columns:
                    if c not in sig:
                        break
                    if c not in used and sortable(c):
                        parts.append(sig[c])
                        used.add(c)
                    if not ops[c] <= POINT_OPS:
                        break  # after a range on c, later sort columns are scattered
        if not parts:
            continue
        sel = max(combined_selectivity(parts), 1.0 / nfiles)
        total += w * (1.0 - sel) * cp
    return total
