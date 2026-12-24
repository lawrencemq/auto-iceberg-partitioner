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

    # --- partitioning guardrails (not in the paper): file sizes
    min_file_bytes: float = 128 * 2**20
    """Smallest healthy data file (on-disk bytes). Partition specs whose files would mostly be
    smaller than this are rejected."""
    max_file_bytes: float = 512 * 2**20
    """Largest compaction target; the table's own target is clamped into
    [min_file_bytes / 0.75, max_file_bytes]."""
    min_healthy_bytes_share: float = 0.85
    """Share of the table's bytes that must sit in files of at least ``min_file_bytes``.
    Measured in bytes so a few small tail partitions are tolerated."""
    max_small_file_share: float = 0.5
    """Share of files allowed below ``min_file_bytes`` (0.5: the median file must be healthy)."""
    file_size_scale: float = 1.0
    """Multiplies ``min_file_bytes`` and ``max_file_bytes``. Only for benchmarking on
    scaled-down tables; see :meth:`scaled_to`."""
    max_partitions: int = 10_000
    max_buckets: int = 1024
    # Multi-field partition specs (e.g. ``day(ts), bucket[16](id)``): up to this many fields.
    # Pairs are built only from fields that are healthy on their own, then coarsened until
    # the joint partitions still pass the file-size guardrails. 1 = single-field specs only.
    # 3 or more extends each accepted spec by one field at a time; a spec must split its
    # parent further and beat every smaller spec it contains by the simplicity tolerance.
    max_partition_fields: int = 2
    max_multi_field_specs: int = 6  # across all column pairs, and as many again per extra field
    pairs_per_column_pair: int = 2  # finest healthy combinations kept per column pair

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
    """Among verified candidates of the same kind within this relative margin of the best,
    pick the one with the fewest columns."""
    layout_preference_margin: float = 0.10
    """Partition first: a costlier kind of layout (partition -> partition+sort -> sort ->
    z-order) is chosen over a cheaper one only if its net gain over the current layout is
    more than this fraction larger."""
    verify_partition_anchor: bool = True
    """Always verify the best partition-only candidate, so the cheapest kind is measured."""
    dynamic_filter_scope: str = "auto"
    """What join-induced (dynamic) filters can prune. ``"partition"``: partition values
    only - Spark, whose runtime filters on Iceberg scans skip files by partition tuple and
    are planned only for partition source columns, so a sort on a join key does not help
    joins. ``"stats"``: also file min/max statistics (Trino, the pyiceberg planner).
    ``"auto"``: ``"partition"`` when the advisor's dialect is Spark, else ``"stats"``."""

    def dynamic_scope_for(self, dialect: str | None) -> str:
        if self.dynamic_filter_scope != "auto":
            if self.dynamic_filter_scope not in ("partition", "stats"):
                raise ValueError(f"dynamic_filter_scope: {self.dynamic_filter_scope!r}")
            return self.dynamic_filter_scope
        return "partition" if (dialect or "").lower() in ("spark", "spark2", "databricks") else "stats"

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

    # --- row groups (pruning inside files)
    row_group_pruning: bool = False
    """Credit row-group skipping inside the files that are read: Parquet readers (Spark's
    Iceberg reader, DuckDB, Trino) skip row groups whose footer statistics rule a filter out.
    The baseline reads the footers of up to ``max_footer_reads`` files (one ranged read
    each); shadow files are cut into row groups of the size those footers show. Off by
    default: the paper's model, and the cheaper one, works at file level."""
    max_footer_reads: int = 2_000
    rows_per_row_group: float | None = None
    """Rows per row group for shadow files. Default: learned from the footers read, or
    128 MiB (Iceberg's write.parquet.row-group-size-bytes) at the table's bytes per row."""

    # --- cost model (Eq. 1), per kind of layout
    file_open_cost: float = 0.02
    """Cost of opening one file, as a fraction of reading one full-size file."""
    partition_cost_factor: float = 2.0
    """Compute to write data into a partition spec (a shuffle by partition), relative to
    reading it once."""
    sort_cost_factor: float = 10.0
    """Compute to write data in a linear sort order, relative to reading it once."""
    clustering_cost_factor: float = 20.0
    """Compute for multi-dimensional clustering (z-order), relative to reading it once
    (paper: ~20 for Liquid clustering)."""
    rewrite_multiplier: float = 2.0
    """A full rewrite reads and writes the table once (paper's CTAS factor)."""
    amortization_windows: float = 1.0
    """How many observation windows a full rewrite's benefit is counted over."""
    write_intensity_threshold: float | None = None
    """Max (bytes written / table size) / scans, for every layout kind. Default: per kind,
    1 / that kind's cost factor, so partitioning survives write rates that rule out sorting."""
    window_days: float = 30.0

    # ---------------------------------------------------------------- helpers

    @classmethod
    def scaled_to(cls, file_bytes: float, **kw) -> "AdvisorConfig":
        """A config whose file-size guardrails are scaled so that ``file_bytes`` plays the
        role of a 512 MiB file. For tests and benchmarks on small tables."""
        return cls(file_size_scale=float(file_bytes) / (512 * 2**20), **kw)

    @property
    def effective_min_file_bytes(self) -> float:
        return self.min_file_bytes * self.file_size_scale

    @property
    def effective_max_file_bytes(self) -> float:
        return self.max_file_bytes * self.file_size_scale

    def target_file_bytes(self, table_target: float) -> float:
        """Compaction target: the table's target clamped to [min / 0.75, max]. The floor keeps
        balanced compaction output (files down to 75% of target, Iceberg's rule) at or
        above ``min_file_bytes``: about 171 MiB with the defaults."""
        lo, hi = self.effective_min_file_bytes / 0.75, self.effective_max_file_bytes
        return float(min(max(table_target, lo), max(hi, lo)))

    def cost_factor(self, layout) -> float:
        """Clustering compute for a layout, in table reads (Eq. 1's c, per kind)."""
        c = self.partition_cost_factor if layout.partition else 0.0
        if layout.sort is not None:
            c += self.clustering_cost_factor if layout.is_zorder else self.sort_cost_factor
        return c

    def effective_write_intensity_threshold(self, layout=None) -> float:
        if self.write_intensity_threshold is not None:
            return self.write_intensity_threshold
        if layout is None:
            return 1.0 / self.sort_cost_factor
        c = self.cost_factor(layout)
        return float("inf") if c <= 0 else 1.0 / c
