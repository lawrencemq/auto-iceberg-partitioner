"""The advisor: the paper's Stages 1-7, run once per call."""

from __future__ import annotations

import itertools
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from . import ddl
from .candidates import (
    HeuristicContext,
    ColumnScore,
    PartitionCandidate,
    PartitionRejection,
    PartitionSizing,
    fmt_bytes,
    spec_str,
    generate_layouts,
    heuristic_benefit,
    partition_candidates,
    score_columns,
    sort_candidates,
    workload_stats,
)
from .config import AdvisorConfig
from .joins import Dimension
from .metadata import TableProfile
from .model import LAYOUT_KINDS, Layout, SortSpec
from .policy import CostModel, required_benefit, write_intensity
from .replay import ReplayResult, replay
from .selectivity import BoundsSelectivity, SampleSelectivity
from .simulate import Sample, SimulationInfo, simulate_layout
from .state import FeedbackStore
from .workload import Workload

log = logging.getLogger(__name__)

KEEP = "keep"
CHANGE = "change"
REMOVE_CLUSTERING = "remove_clustering"


@dataclass
class CandidateReport:
    layout: Layout
    heuristic: float  # Eq. 2-style estimate, scans saved
    adjusted: float  # after feedback correction (Eq. 4)
    passed_threshold: bool = False
    verified: float | None = None  # shadow-verified benefit, scans saved
    replay: ReplayResult | None = field(default=None, repr=False)
    simulation: SimulationInfo | None = field(default=None, repr=False)

    @property
    def score(self) -> float:
        return self.verified if self.verified is not None else self.adjusted


@dataclass
class Recommendation:
    action: str  # keep | change | remove_clustering
    layout: Layout
    current_layout: Layout
    baseline: ReplayResult
    best: CandidateReport | None
    required_benefit: float
    full_rewrite: bool
    write_intensity: float
    costs: CostModel
    column_scores: list[ColumnScore]
    candidates: list[CandidateReport]
    verified: bool
    notes: list[str]
    table_name: str
    stats: dict[str, Any]
    partition_only: CandidateReport | None = None  # best verified partition-only layout
    partition_sizing: PartitionSizing | None = None  # expected files of the chosen spec
    rejected_partitions: list[PartitionRejection] = field(default_factory=list)
    # every partition spec that passed the file-size check, with its sizing
    partition_specs: list[PartitionCandidate] = field(default_factory=list)

    @property
    def baseline_benefit(self) -> float:
        return self.baseline.benefit

    @property
    def estimated_benefit(self) -> float | None:
        return self.best.score if self.best else None

    def to_sql(self, engine: str = "spark", table: str | None = None) -> list[str]:
        table = table or self.table_name
        if self.action == KEEP:
            return []
        if engine == "spark":
            return ddl.spark_sql(table, self.current_layout, self.layout, self.full_rewrite)
        if engine == "trino":
            return ddl.trino_sql(table, self.current_layout, self.layout, self.full_rewrite)
        raise ValueError(f"unknown engine {engine!r}")

    def explain(self, top: int = 8) -> str:
        s = self.stats
        lines = [
            f"Table {self.table_name}: {s['files']} files, {s['bytes'] / 2**20:.1f} MiB, "
            f"{int(s['rows']):,} rows; current layout: {self.current_layout}",
            f"Workload: {s['scans']} scans; filtered columns: "
            + (", ".join(f"{c.column} ({c.frequency:.0%})" for c in self.column_scores[:6]) or "none"),
            f"Baseline (replayed on real manifests): {self.baseline.benefit:.2f} scans saved, "
            f"{self.baseline.bytes_skipped:.1%} of bytes skipped",
        ]
        if self.action == CHANGE and self.best is not None:
            lines.append(f"Recommendation: CHANGE to {self.layout}")
            kind = "verified" if self.best.verified is not None else "estimated (unverified)"
            lines.append(
                f"  {kind} benefit {self.best.score:.2f} scans saved vs baseline "
                f"{self.baseline.benefit:.2f} (required >= {self.required_benefit:.2f})"
            )
            if self.best.replay is not None:
                lines.append(f"  predicted bytes skipped: {self.best.replay.bytes_skipped:.1%}")
            lines.append(
                f"  kind: {self.layout.kind}; cost: {self.costs.incremental:.2f} scans/window to "
                f"maintain on new data; full rewrite {self.costs.full_rewrite:.0f} scans -> "
                + ("rewrite existing data now" if self.full_rewrite else "let new writes adopt the layout")
            )
            if self.partition_sizing is not None:
                lines.append(f"  partition files: {self.partition_sizing.describe()}")
            po = self.partition_only
            if (po is not None and po.replay is not None and self.layout.partition
                    and self.layout.sort is not None and self.best.replay is not None):
                lines.append(
                    f"  staged rollout: partition spec alone -> {po.replay.bytes_skipped:.1%} skipped; "
                    f"adding the sort -> {self.best.replay.bytes_skipped:.1%}"
                )
        elif self.action == REMOVE_CLUSTERING:
            lines.append("Recommendation: REMOVE the write ordering (write-heavy table)")
        else:
            lines.append(f"Recommendation: KEEP {self.current_layout}")
        lines.append(f"Write intensity: {self.write_intensity:.4g}")
        if self.candidates:
            lines.append("Candidates (heuristic / adjusted / verified, scans saved):")
            for c in self.candidates[:top]:
                v = f"{c.verified:8.2f}" if c.verified is not None else "       -"
                flag = "*" if c.passed_threshold else " "
                lines.append(f"  {flag} {c.heuristic:8.2f} {c.adjusted:8.2f} {v}  {c.layout}")
        for r in self.rejected_partitions[:5]:
            lines.append(f"Rejected partition {r.field}: {r.reason}")
        for n in self.notes:
            lines.append(f"Note: {n}")
        return "\n".join(lines)


def _diverse_top_k(cands: list[CandidateReport], cfg: AdvisorConfig) -> list[CandidateReport]:
    out: list[CandidateReport] = []
    per_spec: dict[tuple, int] = {}
    for c in cands:
        spec = tuple(str(p) for p in c.layout.partition)
        if per_spec.get(spec, 0) >= cfg.max_verify_per_partition_spec:
            continue
        per_spec[spec] = per_spec.get(spec, 0) + 1
        out.append(c)
        if len(out) == cfg.top_k_verify:
            break
    return out


def _pick_best(
    pool: list[CandidateReport],
    cfg: AdvisorConfig,
    baseline: float = 0.0,
    incremental: Callable[[Layout], float] | None = None,
    bar: float = float("-inf"),
) -> CandidateReport | None:
    """Partition first, then simplicity.

    Net gain = score - baseline - cost of maintaining the layout on new writes. The best
    net gain wins unless a cheaper kind of layout (partition < partition+sort < sort <
    z-order) gets within ``layout_preference_margin`` of it and clears the bar. Within a
    kind, the fewest columns within ``simplicity_tolerance`` wins.
    """
    if not pool:
        return None
    cost = incremental or (lambda layout: 0.0)

    def net(c: CandidateReport) -> float:
        return c.score - baseline - cost(c.layout)

    best = max(pool, key=net)
    keep = 1.0 + cfg.layout_preference_margin
    cheaper = [c for c in pool
               if c.layout.maintenance_rank < best.layout.maintenance_rank
               and net(c) > 0 and c.score >= bar and net(c) * keep >= net(best)]
    if cheaper:
        rank = min(c.layout.maintenance_rank for c in cheaper)
        best = max((c for c in cheaper if c.layout.maintenance_rank == rank), key=net)
    same = [c for c in pool if c.layout.maintenance_rank == best.layout.maintenance_rank]
    tol = cfg.simplicity_tolerance * max(abs(best.score), 1e-9)
    close = [c for c in same if c.score >= best.score - tol]
    return min(close, key=lambda c: (len(c.layout.columns), -c.score))


class Advisor:
    """Recommend an Iceberg partition spec and write ordering for one table.

    ``table`` is a pyiceberg ``Table`` (``catalog.load_table(...)`` or
    ``StaticTable.from_metadata(...)``). ``workload`` is a :class:`Workload` or an
    iterable of SQL strings / ``(sql, weight)`` pairs referencing the table.
    ``dimensions`` lets joins to filtered dimension tables count as (dynamic) filters.
    """

    def __init__(
        self,
        table: Any,
        workload: Workload | Iterable[str | tuple[str, float]],
        *,
        table_name: str | None = None,
        dialect: str | None = None,
        config: AdvisorConfig | None = None,
        feedback: FeedbackStore | None = None,
        now_ms: int | None = None,
        dimensions: Iterable[Dimension] | None = None,
    ):
        self.table = table
        self.config = config or AdvisorConfig()
        self.dialect = dialect
        self.dynamic_filter_scope = self.config.dynamic_scope_for(dialect)
        self.feedback = feedback
        self.now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        ident = getattr(table, "name", lambda: ("table",))()
        self.table_name = table_name or ".".join(p for p in ident if p)
        self.profile = TableProfile.from_table(table)
        if isinstance(workload, Workload):
            self.workload = workload
        else:
            short = table_name or (ident[-1] if ident else "table")
            self.workload = Workload.from_sql(workload, short, table.schema(), dialect, dimensions=dimensions)

    @staticmethod
    def _load_row_groups(prof: TableProfile, wl: Workload, cfg: AdvisorConfig, notes: list[str]) -> float:
        """Attach the baseline's row-group statistics; return rows per row group for shadow files."""
        from .rowgroups import DEFAULT_ROW_GROUP_BYTES, read_row_groups

        wanted = [c for c in wl.column_frequency() if c in prof.columns]
        rg = read_row_groups(prof.table, prof.tasks, prof.files, prof.columns, cfg.max_footer_reads, wanted)
        prof.files.row_groups = rg
        if cfg.rows_per_row_group:
            per = float(cfg.rows_per_row_group)
        elif rg.read_files:
            per = rg.rows_per_row_group
        else:
            per = DEFAULT_ROW_GROUP_BYTES / max(prof.bytes_per_row, 1e-9)
        skipped = prof.num_files - rg.read_files
        notes.append(
            f"row-group pruning: {len(rg.parent):,} row groups in {rg.read_files:,} footers read "
            f"(~{rg.mean_per_file:.1f} per file); shadow files use {per:,.0f} rows per row group"
            + (f"; {skipped:,} smaller files beyond max_footer_reads count at file level" if skipped else "")
        )
        return per

    def recommend(self, verify: bool = True) -> Recommendation:
        cfg, prof, wl = self.config, self.profile, self.workload
        scope = self.dynamic_filter_scope
        notes: list[str] = []
        dyn = sorted(set().union(*(s.dynamic_columns for s in wl.scans))) if len(wl) else []
        if scope == "partition" and dyn:
            notes.append(
                f"join filters on {', '.join(dyn)} prune by partition values only (Spark runtime "
                "filtering): partitioning on a join key helps joins, sorting on it does not"
            )
        uuid = prof.table_uuid
        rows_per_file = prof.rows_per_file(cfg.rows_per_file, cfg.small_file_fraction)
        if cfg.rows_per_file is None and prof.has_small_files(cfg.small_file_fraction):
            notes.append(
                f"small files: typical file holds {prof.observed_rows_per_file:,.0f} rows vs "
                f"{rows_per_file:,.0f} at the target size; candidates are simulated as compacted"
            )
        dels = getattr(prof, "deletes", None)
        if dels is not None and dels.files:
            overhead = prof.files.scan_bytes() / prof.total_bytes - 1 if prof.total_bytes else 0.0
            notes.append(
                f"{dels.describe(prof.files.total_rows)}: a full scan reads {overhead:.0%} more "
                "than the live data. The baseline counts this overhead; a rewrite (any layout, "
                "including the current one) removes it"
                + (". Equality deletes are matched by partition only, and deleted rows are not "
                   "removed from the sample" if dels.equality_files else "")
            )
        if prof.num_files:
            blind = [c for c in sorted(wl.column_frequency()) if c in prof.columns
                     and prof.files.lo[c].dtype != object and not np.isfinite(prof.files.lo[c]).any()
                     and not prof.files.partitioned_on(c).any()]
            if blind:
                notes.append(
                    f"no file statistics for {', '.join(blind)}: the writer did not record min/max "
                    "(metrics mode 'none', or nested fields written by pyiceberg), so a sort on them "
                    "cannot prune until it does; partitioning still can"
                )
        rows_per_rg = None
        if cfg.row_group_pruning and prof.num_files:
            rows_per_rg = self._load_row_groups(prof, wl, cfg, notes)
        file_cost = cfg.file_open_cost * prof.full_file_bytes(rows_per_file)
        colprojs = np.array([prof.colproj(s) for s in wl.scans], dtype=np.float64)
        baseline = replay(wl, prof.files, colprojs, file_cost, scope)
        current = prof.current_layout
        stats = {
            "files": prof.num_files,
            "bytes": prof.total_bytes,
            "rows": prof.total_rows,
            "delete_files": dels.files if dels is not None else 0,
            "scans": len(wl),
            "rows_per_file": rows_per_file,
        }

        # ---- Stage 2: candidate identification
        filtered = [c for c in wl.column_frequency() if c in prof.columns]
        sample: Sample | None = None
        if verify and filtered and prof.num_files:
            sample = Sample.from_table(prof, filtered, cfg.sample_bytes, cfg.max_sample_rows, cfg.seed)
            estimator = SampleSelectivity(sample)
            stats.update(sample_rows=sample.num_rows, sample_files=sample.files_sampled,
                         sample_fraction=sample.fraction)
        else:
            estimator = BoundsSelectivity(prof.files)
        ws = workload_stats(wl, estimator, prof)
        scores = score_columns(ws, cfg)
        b_max = ws.max_benefit()

        n_changes = prof.layout_changes
        if self.feedback is not None:
            n_changes = max(n_changes, self.feedback.changes(uuid))
        eligible = float(sum(s.weight for s in wl.scans if s.predicates))
        written = prof.bytes_written(cfg.window_days, self.now_ms)
        wi = write_intensity(written, prof.total_bytes, eligible)
        bar = required_benefit(baseline.benefit, n_changes, cfg, b_max)

        def cost_of(layout: Layout) -> CostModel:
            return CostModel.build(written, prof.total_bytes, cfg, layout)

        rejected: list[PartitionRejection] = []
        parts = partition_candidates(scores, ws, prof, estimator, cfg, rows_per_file, rejected)
        if cfg.include_partitioning and not parts and prof.total_bytes < 2 * cfg.effective_min_file_bytes:
            notes.append(
                f"table ({fmt_bytes(prof.total_bytes)}) is smaller than two "
                f"{fmt_bytes(cfg.effective_min_file_bytes)} files: no partitioning"
            )
        sizing_of = {p.key: p.sizing for p in parts}
        sorts = sort_candidates(scores, cfg)
        layouts = generate_layouts(parts, sorts, cfg)
        ctx = HeuristicContext(
            ws,
            files_estimate=max(prof.total_rows / rows_per_file, 1.0) if rows_per_file else 1.0,
            partitions={k: v for p in parts for k, v in p.field_partitions.items()},
            dynamic_filter_scope=self.dynamic_filter_scope,
        )

        # ---- Stage 3: feedback re-ranking; Stage 4: thresholds
        cands: list[CandidateReport] = []
        for layout in layouts:
            est = heuristic_benefit(layout, ctx)
            delta = self.feedback.correction(uuid, layout.key) if self.feedback else None
            adj = est + (delta * len(wl) if delta is not None else 0.0)
            cands.append(CandidateReport(layout, est, adj, passed_threshold=adj >= bar))
        # Ties (the heuristic saturates when filters are very selective) go to the simpler
        # layout: cheaper kind, then fewer partition fields, then fewer columns.
        cands.sort(key=lambda c: (-round(c.adjusted, 9), c.layout.maintenance_rank,
                                  len(c.layout.partition), len(c.layout.columns)))
        to_verify = _diverse_top_k([c for c in cands if c.passed_threshold], cfg)
        if (
            not to_verify and cands and cfg.one_time_verification
            and not (self.feedback and self.feedback.verified_before(uuid))
        ):
            to_verify = _diverse_top_k(cands, cfg)
            notes.append("no candidate cleared the heuristic bar; running the one-time verification")

        if to_verify and scores and cfg.verify_anchor:
            anchor_key = Layout((), SortSpec((scores[0].column,))).key
            if all(c.layout.key != anchor_key for c in to_verify):
                anchor = next((c for c in cands if c.layout.key == anchor_key), None)
                if anchor is not None:
                    to_verify.append(anchor)
        if to_verify and cfg.verify_partition_anchor:
            if not any(c.layout.kind == "partition" for c in to_verify):
                anchor = next((c for c in cands if c.layout.kind == "partition"), None)
                if anchor is not None:
                    to_verify.append(anchor)

        # A multi-field spec must beat every smaller spec it contains: verify those too, so the
        # simplicity rule can fall back to fewer fields when the extra one adds little.
        keys = {c.layout.key for c in to_verify}

        def add(layout: Layout) -> None:
            if layout.key not in keys:
                match = next((x for x in cands if x.layout.key == layout.key), None)
                if match is not None:
                    to_verify.append(match)
                    keys.add(layout.key)

        # Partition first: a verified partition+sort is compared with its partition alone.
        for c in list(to_verify):
            if c.layout.partition and c.layout.sort is not None:
                add(Layout(c.layout.partition))
        for c in list(to_verify):
            if len(c.layout.partition) < 2:
                continue
            fields = c.layout.partition
            for r in range(1, len(fields)):
                for sub in itertools.combinations(fields, r):  # every smaller spec it contains
                    add(Layout(sub))

        # ---- Stage 5: shadow verification
        verified = bool(verify and sample is not None and sample.num_rows and to_verify)
        if verified:
            assert sample is not None
            for c in to_verify:
                files, info = simulate_layout(
                    sample, c.layout, prof.types, rows_per_file, prof.bytes_per_row,
                    cfg.min_rows_per_shadow_file, rows_per_rg,
                )
                c.replay = replay(wl, files, colprojs, file_cost, scope)
                c.verified = c.replay.benefit
                c.simulation = info
                if self.feedback is not None:
                    self.feedback.record(uuid, c.layout.key, c.heuristic, c.verified, len(wl))
            if any(c.simulation and c.simulation.low_density for c in to_verify):
                notes.append(
                    "sample is sparse relative to file size (shadow files below "
                    f"{cfg.min_rows_per_shadow_file} rows); raise sample_bytes for tighter estimates"
                )
            if not current.is_trivial:
                files, _ = simulate_layout(sample, current, prof.types, rows_per_file,
                                           prof.bytes_per_row, cfg.min_rows_per_shadow_file, rows_per_rg)
                stats["current_layout_simulated"] = replay(wl, files, colprojs, file_cost, scope).benefit
            if self.feedback is not None:
                self.feedback.mark_verified(uuid)
                self.feedback.save()
            pool = to_verify
        else:
            pool = to_verify or cands[:1]
            if cands:
                notes.append("recommendation is based on heuristic estimates only (verify=False)")

        # Write-intensity gate (Eq. 7), per kind: cheap layouts survive higher write rates.
        allowed = [c for c in pool if wi <= cfg.effective_write_intensity_threshold(c.layout)]
        gated = sorted({c.layout.kind for c in pool} - {c.layout.kind for c in allowed},
                       key=LAYOUT_KINDS.index)
        if gated and eligible:
            notes.append(f"write intensity {wi:.3g} rules out {', '.join(gated)} layouts: "
                         "maintaining them would cost more than they save")
        best = _pick_best(allowed, cfg, baseline.benefit, lambda L: cost_of(L).incremental, bar)
        partition_only = max((c for c in pool if c.layout.kind == "partition" and c.verified is not None),
                             key=lambda c: c.score, default=None)
        costs = cost_of(best.layout if best is not None else current)

        # ---- decision (Stage 6) with TCO gating
        action = KEEP
        sort_gate = cfg.effective_write_intensity_threshold(Layout(current.partition, current.sort))
        if eligible == 0:
            notes.append("no scan filters on a column of this table; nothing to optimize")
        elif best is None:
            if current.sort is not None and wi > sort_gate:
                action = REMOVE_CLUSTERING
        elif best.layout.key != current.key:
            delta = best.score - baseline.benefit
            if best.score < bar:
                notes.append(
                    f"best candidate ({best.score:.2f}) does not clear the required benefit ({bar:.2f})"
                )
            elif costs.net_incremental(delta) <= 0:
                notes.append("improvement does not pay for clustering new writes")
            else:
                action = CHANGE
        if action == KEEP and current.sort is not None and wi > sort_gate:
            action = REMOVE_CLUSTERING

        layout = best.layout if (action == CHANGE and best) else (
            Layout(current.partition, None) if action == REMOVE_CLUSTERING else current
        )
        full_rewrite = bool(
            action == CHANGE and best is not None
            and costs.rewrite_pays_off(best.score - baseline.benefit, cfg)
        )
        return Recommendation(
            action=action,
            layout=layout,
            current_layout=current,
            baseline=baseline,
            best=best,
            required_benefit=bar,
            full_rewrite=full_rewrite,
            write_intensity=wi,
            costs=costs,
            column_scores=scores,
            candidates=cands,
            verified=verified,
            notes=notes,
            table_name=self.table_name,
            stats=stats,
            partition_only=partition_only,
            partition_sizing=(sizing_of.get(spec_str(layout.partition))
                              if action == CHANGE and layout.partition else None),
            rejected_partitions=rejected,
            partition_specs=parts,
        )
