"""Wall-clock checks: query latency before and after a layout change, and cost calibration.

The advisor scores layouts in bytes skipped and prices them with constants from the paper
(a z-order rewrite costs about 20 table reads). Both are proxies. This module measures the
real quantities on an engine:

* :func:`time_queries` runs each query a few times and keeps the median.
* :func:`compare_latency` times a workload on the table as it is and on a rewritten copy in
  the recommended layout, next to the bytes the advisor predicted.
* :func:`calibrate` times a full scan, a rewrite in each kind of layout and the cost of
  many small files, and turns them into ``AdvisorConfig`` cost factors for this engine.

Everything here runs queries and rewrites, so point it at a copy or a sample of the table,
on a quiet cluster: timings on a shared one are noisy.
"""

from __future__ import annotations

import dataclasses
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .config import AdvisorConfig
from .model import Layout


def _timed(fn: Callable[[], Any], repeats: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(max(repeats, 1)):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


@dataclass
class QueryTiming:
    sql: str
    runs: list[float]

    @property
    def seconds(self) -> float:
        return statistics.median(self.runs)


def time_queries(engine: Any, sql: Sequence[str], table: str, *, repeats: int = 3,
                 warmup: int = 1) -> list[QueryTiming]:
    """Median wall-clock seconds of each query over ``repeats`` runs, after ``warmup`` runs
    (JIT, metadata and file-system caches)."""
    return [QueryTiming(q, _timed(lambda q=q: engine.run_query(q, table), repeats, warmup)) for q in sql]


@dataclass
class LatencyComparison:
    before: list[QueryTiming]
    after: list[QueryTiming]
    predicted_bytes_fraction: np.ndarray | None = None  # per query, from the advisor's replay
    measured_bytes_fraction: np.ndarray | None = None  # per query, from the engine
    weights: np.ndarray | None = None

    @property
    def speedups(self) -> np.ndarray:
        return np.array([b.seconds / max(a.seconds, 1e-9) for b, a in zip(self.before, self.after)])

    @property
    def total_before(self) -> float:
        w = self.weights if self.weights is not None else np.ones(len(self.before))
        return float((w * np.array([t.seconds for t in self.before])).sum())

    @property
    def total_after(self) -> float:
        w = self.weights if self.weights is not None else np.ones(len(self.after))
        return float((w * np.array([t.seconds for t in self.after])).sum())

    @property
    def time_saved(self) -> float:
        """Fraction of the workload's (weighted) wall-clock time the new layout saves."""
        return 1.0 - self.total_after / self.total_before if self.total_before > 0 else 0.0

    def table(self) -> str:
        rows = ["| query | before s | after s | speedup | bytes read (predicted) | bytes read (measured) |",
                "|---|---:|---:|---:|---:|---:|"]
        for i, (b, a) in enumerate(zip(self.before, self.after)):
            p = "" if self.predicted_bytes_fraction is None else f"{self.predicted_bytes_fraction[i]:.1%}"
            m = "" if self.measured_bytes_fraction is None else f"{self.measured_bytes_fraction[i]:.1%}"
            q = " ".join(b.sql.split())
            q = q if len(q) <= 70 else q[:67] + "..."
            rows.append(f"| `{q}` | {b.seconds:.3f} | {a.seconds:.3f} | {b.seconds / max(a.seconds, 1e-9):.1f}x | {p} | {m} |")
        rows.append(f"| **workload** | {self.total_before:.3f} | {self.total_after:.3f} | "
                    f"{self.total_before / max(self.total_after, 1e-9):.1f}x | | |")
        return "\n".join(rows)


def compare_latency(engine: Any, table: str, layout: Layout, sql: Sequence[str], *,
                    copy: str | None = None, repeats: int = 3, warmup: int = 1,
                    recommendation: Any = None, weights: Sequence[float] | None = None) -> LatencyComparison:
    """Time ``sql`` on ``table``, then on ``copy`` (default ``<table>_rewritten``), a copy
    of it moved to ``layout`` with the engine's own DDL. ``sql`` names ``table``; the copy's
    queries name the copy. The original table is not changed."""
    copy = copy or f"{table}_rewritten"
    before = time_queries(engine, sql, table, repeats=repeats, warmup=warmup)
    engine.copy_table(table, copy)
    engine.apply(copy, layout)
    renamed = [_rename(q, table, copy) for q in sql]
    after = time_queries(engine, renamed, copy, repeats=repeats, warmup=warmup)
    for t, q in zip(after, sql):
        t.sql = q
    measured = np.array([engine.scan_metrics(q, copy).bytes_fraction for q in renamed])
    predicted = None
    if recommendation is not None and recommendation.best is not None and recommendation.best.replay is not None:
        predicted = recommendation.best.replay.bytes_fraction
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    return LatencyComparison(before, after, predicted, measured, w)


def _rename(sql: str, old: str, new: str) -> str:
    import re

    return re.sub(rf"\b{re.escape(old)}\b", new, sql)


# --------------------------------------------------------------------------- calibration


@dataclass
class Calibration:
    """Measured costs on one engine and table, in units of one full scan of that table."""

    engine: str
    table_bytes: float
    scan_seconds: float
    rewrite_seconds: dict[str, float] = field(default_factory=dict)  # kind -> seconds
    factors: dict[str, float] = field(default_factory=dict)  # AdvisorConfig field -> value
    file_open_seconds: float | None = None
    rewrite_multiplier: float = 2.0

    def apply(self, config: AdvisorConfig | None = None) -> AdvisorConfig:
        """``config`` (default: the defaults) with the measured cost factors."""
        return dataclasses.replace(config or AdvisorConfig(), **self.factors)

    def describe(self) -> str:
        defaults = AdvisorConfig()
        lines = [f"{self.engine}: full scan of {self.table_bytes / 2**20:,.1f} MiB in {self.scan_seconds:.2f} s"]
        for kind, s in self.rewrite_seconds.items():
            lines.append(f"  rewrite as {kind}: {s:.2f} s = {s / self.scan_seconds:.1f} scans")
        for k, v in self.factors.items():
            lines.append(f"  {k} = {v:.3g} (default {getattr(defaults, k):.3g})")
        return "\n".join(lines)


_FACTOR = {"partition": "partition_cost_factor", "sort": "sort_cost_factor", "zorder": "clustering_cost_factor"}


def calibrate(engine: Any, table: str, layouts: Sequence[Layout], *, repeats: int = 2,
              small_files: int | None = None, full_file_bytes: float | None = None,
              rewrite_multiplier: float = 2.0, scratch: str | None = None) -> Calibration:
    """Measure cost factors for ``engine`` on (a copy of) ``table``.

    Each layout in ``layouts`` must be a pure ``partition``, ``sort`` or ``zorder`` layout;
    a copy of the table is moved to it with the engine's DDL (spec change plus
    ``rewrite_data_files``) and timed. The cost model charges a full rewrite
    ``rewrite_multiplier * factor`` table scans, so ``factor = rewrite / (multiplier * scan)``.

    With ``small_files``, the table is also copied into that many files and scanned:
    the extra time per extra file, against the time to read ``full_file_bytes`` (default:
    the table's target file size), is ``file_open_cost``.
    """
    from .metadata import TableProfile

    scratch = scratch or f"{table}_calib"
    prof = TableProfile.from_table(engine.load_table(table))
    base = f"{scratch}_base"
    engine.copy_table(table, base, num_files=max(prof.num_files, 1))  # same file count as the table
    nb = TableProfile.from_table(engine.load_table(base)).num_files
    scan = statistics.median(_timed(lambda: engine.full_scan(base), repeats, 1))
    cal = Calibration(engine.name, prof.total_bytes, scan, rewrite_multiplier=rewrite_multiplier)
    for layout in layouts:
        kind = layout.kind
        if kind not in _FACTOR:
            raise ValueError(f"calibrate one kind at a time (partition, sort or zorder), got {kind}")
        runs = []
        for _ in range(max(repeats, 1)):
            engine.copy_table(table, scratch)
            t0 = time.perf_counter()
            engine.apply(scratch, layout)
            runs.append(time.perf_counter() - t0)
        cal.rewrite_seconds[kind] = statistics.median(runs)
        cal.factors[_FACTOR[kind]] = max(cal.rewrite_seconds[kind] / (rewrite_multiplier * scan), 0.0)
    if small_files:
        many = f"{scratch}_small"
        engine.copy_table(table, many, num_files=small_files)
        n = TableProfile.from_table(engine.load_table(many)).num_files
        t_many = statistics.median(_timed(lambda: engine.full_scan(many), repeats, 1))
        if n <= nb:
            raise ValueError(f"small_files={small_files} gave {n} files, not more than the table's {nb}")
        per_file = max(t_many - scan, 0.0) / (n - nb)
        cal.file_open_seconds = per_file
        ffb = full_file_bytes or float(prof.target_file_size_bytes)
        seconds_per_full_file = scan / max(prof.total_bytes, 1.0) * ffb
        cal.factors["file_open_cost"] = per_file / seconds_per_full_file if seconds_per_full_file > 0 else 0.0
    return cal
