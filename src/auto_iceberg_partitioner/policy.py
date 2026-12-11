"""Thresholding and cost policy (paper Sections 3.1, 3.6 and 3.8)."""

from __future__ import annotations

from dataclasses import dataclass

from .config import AdvisorConfig


def required_benefit(b_current: float, n_changes: int, config: AdvisorConfig, b_max: float | None = None) -> float:
    """Minimum benefit a new layout must reach to replace the current one.

    Exponential hysteresis (Eq. 5): ``B_current + alpha**n - 1``; and a relative margin
    ``theta``, relaxed toward 1 when the current layout is far from the best possible.
    """
    exp_bar = b_current + config.alpha**n_changes - 1.0
    theta = config.theta
    if b_max and b_max > 0 and b_current > 0:
        theta = 1.0 + (config.theta - 1.0) * min(1.0, b_current / b_max)
    rel_bar = theta * b_current if b_current > 0 else b_current
    return max(exp_bar, rel_bar)


def write_intensity(bytes_written: float, table_bytes: float, eligible_scans: float) -> float:
    """Eq. 7: (BytesWritten / TableSize) / NumScansEligible."""
    if table_bytes <= 0:
        return 0.0
    return (bytes_written / table_bytes) / max(eligible_scans, 1.0)


@dataclass
class CostModel:
    """Eq. 1 in units of full-table scans per observation window."""

    full_rewrite: float  # one-time cost of re-clustering all existing data
    incremental: float  # per-window cost of clustering newly written data

    @classmethod
    def build(cls, bytes_written: float, table_bytes: float, config: AdvisorConfig,
              layout=None) -> "CostModel":
        """Costs of keeping ``layout`` (default: a z-ordered layout, the paper's case)."""
        written_frac = bytes_written / table_bytes if table_bytes > 0 else 0.0
        factor = config.clustering_cost_factor if layout is None else config.cost_factor(layout)
        return cls(
            full_rewrite=config.rewrite_multiplier * max(factor, 1.0),
            incremental=factor * written_frac,
        )

    def net_incremental(self, delta: float) -> float:
        return delta - self.incremental

    def rewrite_pays_off(self, delta: float, config: AdvisorConfig) -> bool:
        """Benefit-gap analysis: rewrite old data only if the gap outweighs the rewrite."""
        return delta * config.amortization_windows > self.full_rewrite
