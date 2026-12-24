"""Trace replay: evaluate a workload's predicates against a set of file statistics.

Used for both the exact baseline (the table's real manifests) and verification
(shadow files of a simulated layout), so both are measured with the same yardstick.

Units: a scan's *saved* value is the fraction of one full-table scan it avoids,
``ColProj(q) * (1 - bytes_read/table_bytes)`` minus a per-file open overhead. Summing
over the workload gives "full-table scans saved", the paper's benefit unit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metadata import FileSet
from .model import Predicate
from .predicates import file_mask, partition_value_mask
from .workload import Workload


@dataclass
class ReplayResult:
    bytes_fraction: np.ndarray  # per scan: bytes read / table bytes
    files_read: np.ndarray  # per scan
    saved: np.ndarray  # per scan: scans saved (see module doc)
    weights: np.ndarray
    total_files: int

    @property
    def benefit(self) -> float:
        return float((self.weights * self.saved).sum())

    @property
    def pruning_rate(self) -> float:
        """Weighted mean fraction of files skipped (the paper's ``prune(q)``)."""
        if self.total_files == 0 or self.weights.sum() == 0:
            return 0.0
        rates = 1.0 - self.files_read / self.total_files
        return float((self.weights * rates).sum() / self.weights.sum())

    @property
    def bytes_skipped(self) -> float:
        if self.weights.sum() == 0:
            return 0.0
        return float((self.weights * (1 - self.bytes_fraction)).sum() / self.weights.sum())


def replay(
    workload: Workload,
    files: FileSet,
    colprojs: np.ndarray,
    file_cost_bytes: float = 0.0,
    dynamic_filter_scope: str = "stats",
) -> ReplayResult:
    """``dynamic_filter_scope`` says what join-induced (dynamic) filters can prune:
    ``"stats"`` - file min/max statistics and partition values (Trino, the pyiceberg
    planner); ``"partition"`` - partition values only (Spark: Iceberg's runtime filter
    evaluates each file's partition tuple, and Spark plans dynamic partition pruning
    only on partition source columns).
    """
    n = len(workload)
    # Fractions are of the table's live data: what a compacted table holds. Merge-on-read
    # tables also read delete files with every data file, so their fractions can exceed 1.
    total_bytes = files.live_bytes
    full = files.scan_bytes() / total_bytes if total_bytes > 0 else 1.0
    bf = np.full(n, full)
    fr = np.full(n, float(len(files)))
    rg = files.row_groups
    caches: dict[int, dict[Predicate, np.ndarray]] = {}

    def mask(scan, fs: FileSet) -> np.ndarray:
        cache = caches.setdefault(id(fs), {})
        if dynamic_filter_scope == "partition" and scan.dynamic_columns:
            static = [p for p in scan.predicates if p.column not in scan.dynamic_columns]
            m = file_mask(static, fs, cache)
            for p in scan.predicates:
                if p.column in scan.dynamic_columns:
                    m &= partition_value_mask(p, fs)
            return m
        return file_mask(scan.predicates, fs, cache)

    for i, scan in enumerate(workload.scans):
        if not scan.predicates or len(files) == 0:
            continue
        m = mask(scan, files)
        fr[i] = float(m.sum())  # files opened: their footers are read even if no row group is
        if rg is None:
            bf[i] = files.scan_bytes(m) / total_bytes if total_bytes > 0 else 1.0
            continue
        rm = mask(scan, rg.stats) & m[rg.parent]
        read = float(rg.stats.bytes[rm].sum())
        if files.delete_bytes is not None:
            hit = np.zeros(len(files), dtype=bool)
            hit[rg.parent[rm]] = True
            read += float(files.delete_bytes[hit].sum())
        bf[i] = read / total_bytes if total_bytes > 0 else 1.0
    overhead = fr * file_cost_bytes / total_bytes if total_bytes > 0 else np.zeros(n)
    saved = colprojs * (1.0 - bf) - overhead
    weights = np.array([s.weight for s in workload.scans], dtype=np.float64)
    return ReplayResult(bf, fr, saved, weights, len(files))
