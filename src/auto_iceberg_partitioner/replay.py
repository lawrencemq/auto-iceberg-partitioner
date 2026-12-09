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
from .predicates import file_mask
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
) -> ReplayResult:
    n = len(workload)
    total_bytes = files.total_bytes
    bf = np.ones(n)
    fr = np.full(n, float(len(files)))
    cache: dict[Predicate, np.ndarray] = {}
    for i, scan in enumerate(workload.scans):
        if not scan.predicates or len(files) == 0:
            continue
        m = file_mask(scan.predicates, files, cache)
        fr[i] = float(m.sum())
        bf[i] = float(files.bytes[m].sum() / total_bytes) if total_bytes > 0 else 1.0
    overhead = fr * file_cost_bytes / total_bytes if total_bytes > 0 else np.zeros(n)
    saved = colprojs * (1.0 - bf) - overhead
    weights = np.array([s.weight for s in workload.scans], dtype=np.float64)
    return ReplayResult(bf, fr, saved, weights, len(files))
