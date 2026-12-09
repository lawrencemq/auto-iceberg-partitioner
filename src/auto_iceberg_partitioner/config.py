"""Advisor configuration. Defaults follow the AutoLiquid paper where it gives a value."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AdvisorConfig:
    # --- candidate identification (Stage 2)
    min_predicate_frequency: float = 0.01
    """Phase-1 filter: a column must be filtered by this weighted share of scans."""
    top_single_columns: int = 5
    """Single columns kept (by Eq. 2 benefit) to build multi-column keys from."""
    max_key_columns: int = 3
    """Max columns in a sort key. The paper caps at 2; 81% of its regressions came from that cap."""
    include_zorder: bool = True
    include_partitioning: bool = True

    # --- partitioning guardrails (not in the paper)
    min_partition_bytes: float | None = None
    """Smallest average partition worth creating. Default: one full-size data file."""
    max_partitions: int = 10_000
    max_buckets: int = 1024

    # --- thresholds (Stage 4)
    alpha: float = 2.0
    """Exponential hysteresis base: B_new >= B_current + alpha**n - 1."""
    theta: float = 1.1
    """Relative margin: B_new >= theta * B_current (relaxed with headroom)."""
    top_k_verify: int = 6
    """Candidates verified per run (paper: 6 captures >99% of the benefit)."""
    max_verify_per_partition_spec: int = 3
    """Diversity: cap verification slots taken by candidates sharing one partition spec."""
    verify_anchor: bool = True
    """Always verify the best single column (by Eq. 2) as a plain sort key. The backoff
    heuristic credits every extra column, so simple keys otherwise rarely get verified."""
    one_time_verification: bool = True
    """Verify the top candidates even if none clears the heuristic bar, when no feedback
    store says the table was verified before (paper's one-time verification)."""
    simplicity_tolerance: float = 0.02
    """Among verified candidates within this relative margin of the best, pick the one
    with the fewest columns."""

    # --- shadow verification (Stage 5)
    sample_bytes: float = 20 * 2**30
    max_sample_rows: int = 2_000_000
    min_rows_per_shadow_file: int = 50
    rows_per_file: float | None = None
    """Rows per full data file. Default: learned from the table's current files."""
    small_file_fraction: float = 0.1
    """If even the larger files hold fewer rows than this fraction of the target file size,
    the table is treated as streaming-style and candidates are simulated at the target size."""
    seed: int = 0

    # --- cost model (Eq. 1)
    file_open_cost: float = 0.02
    """Cost of opening one file, as a fraction of reading one full-size file."""
    clustering_cost_factor: float = 20.0
    """Compute to cluster data, relative to reading it once (paper: ~20)."""
    rewrite_multiplier: float = 2.0
    """A full rewrite reads and writes the table once (paper's CTAS factor)."""
    amortization_windows: float = 1.0
    """How many observation windows a full rewrite's benefit is counted over."""
    write_intensity_threshold: float | None = None
    """Max (bytes written / table size) / scans. Default: 1 / clustering_cost_factor."""
    window_days: float = 30.0

    def effective_write_intensity_threshold(self) -> float:
        if self.write_intensity_threshold is not None:
            return self.write_intensity_threshold
        return 1.0 / self.clustering_cost_factor
