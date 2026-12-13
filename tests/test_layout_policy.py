"""Partition-first selection and file-size guardrails.

Unit tests of the policy, plus end-to-end checks on the retail warehouse with file-size
thresholds scaled to the test table (``AdvisorConfig.scaled_to``): a 2,000-row file plays the
role of a 512 MiB file, so 128 MiB corresponds to 500 rows.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from auto_iceberg_partitioner import (
    Advisor,
    AdvisorConfig,
    CandidateReport,
    Layout,
    PartitionFieldSpec,
    SortSpec,
    TableProfile,
    Workload,
    bench,
)
from auto_iceberg_partitioner import warehouse as W
from auto_iceberg_partitioner.advisor import CHANGE, _pick_best
from auto_iceberg_partitioner.candidates import size_partitions
from auto_iceberg_partitioner.policy import CostModel

MiB = 2**20
P = Layout((PartitionFieldSpec("d", "day"),))
PS = Layout((PartitionFieldSpec("d", "day"),), SortSpec(("a",)))
S = Layout(sort=SortSpec(("d",)))
Z = Layout(sort=SortSpec(("d", "a"), "zorder"))


# --------------------------------------------------------------------------- unit


def test_layout_kinds_rank_partition_first():
    assert [L.kind for L in (P, PS, S, Z)] == ["partition", "partition+sort", "sort", "zorder"]
    assert [L.maintenance_rank for L in (P, PS, S, Z)] == [1, 2, 3, 4]
    assert Layout((PartitionFieldSpec("d", "day"),), SortSpec(("a", "b"), "zorder")).kind == "zorder"
    assert Layout(sort=SortSpec(("a",), "zorder")).kind == "sort"  # 1-column z-order is a sort


def test_cost_factors_and_write_gates_by_kind():
    cfg = AdvisorConfig()
    costs = [cfg.cost_factor(L) for L in (P, PS, S, Z)]
    assert costs[0] < costs[2] < costs[3] and costs[0] < costs[1]
    # A write rate that rules out sorting still allows partitioning.
    wi = 0.2
    assert wi <= cfg.effective_write_intensity_threshold(P)
    assert wi > cfg.effective_write_intensity_threshold(S)
    assert wi > cfg.effective_write_intensity_threshold(Z)
    # Explicit threshold overrides every kind.
    strict = AdvisorConfig(write_intensity_threshold=1e-4)
    assert strict.effective_write_intensity_threshold(P) == 1e-4
    # Maintenance cost on new writes follows the kind.
    inc = [CostModel.build(10, 100, cfg, L).incremental for L in (P, S, Z)]
    assert inc[0] < inc[1] < inc[2]


def _c(layout, score):
    return CandidateReport(layout, score, score, True, verified=score)


def test_pick_best_prefers_partition_within_margin():
    cfg = AdvisorConfig(layout_preference_margin=0.10)
    # z-order gains 100, partition-only 95: within 10% -> partition wins.
    assert _pick_best([_c(Z, 100), _c(P, 95), _c(S, 97)], cfg).layout == P
    # partition-only gains only 80: z-order is worth its cost.
    assert _pick_best([_c(Z, 100), _c(P, 80)], cfg).layout == Z
    # partition+sort (rank 2) beats sort (rank 3) and z-order within the margin.
    assert _pick_best([_c(Z, 100), _c(PS, 93), _c(S, 99)], cfg).layout == PS
    # a cheaper layout must still clear the hysteresis bar
    assert _pick_best([_c(Z, 100), _c(P, 95)], cfg, bar=96).layout == Z
    # maintenance cost on new writes counts against costlier kinds
    cost = {P.key: 0.0, Z.key: 30.0}
    assert _pick_best([_c(Z, 100), _c(P, 80)], cfg, 0.0, lambda L: cost[L.key]).layout == P


def test_size_partitions_even_split_like_iceberg_rewrite():
    s = size_partitions(np.array([600.0, 300.0]) * MiB, 512 * MiB, 128 * MiB, "sample")
    assert s.files == 2  # 600 -> one 600 MiB file (remainder 88 < 75% of 512); 300 -> one
    s = size_partitions(np.array([1000.0]) * MiB, 512 * MiB, 128 * MiB, "sample")
    assert s.files == 2 and s.median_file_bytes == pytest.approx(500 * MiB)
    assert s.healthy_bytes_share == 1.0 and s.small_file_share == 0.0


def test_size_partitions_rejects_over_partitioning_tolerates_small_tail():
    cfg = AdvisorConfig()
    target = cfg.target_file_bytes(512 * MiB)
    tiny = size_partitions(np.full(1000, 1.0 * MiB), target, 128 * MiB, "sample")
    assert not tiny.acceptable(cfg) and "under 128.0 MiB" in tiny.reason(cfg)
    # Skew: three big partitions and a tail of 20 tiny ones -> fine (bytes are healthy).
    skew = size_partitions(np.r_[np.full(3, 10_000.0), np.full(20, 1.0)] * MiB, target, 128 * MiB, "sample")
    assert skew.acceptable(cfg), skew.describe()
    assert skew.small_file_share > 0
    # ...but a tail with more tiny files than healthy ones is rejected (median file too small).
    long_tail = size_partitions(np.r_[np.full(3, 10_000.0), np.full(200, 1.0)] * MiB, target, 128 * MiB, "sample")
    assert not long_tail.acceptable(cfg)


def test_target_file_size_is_clamped_to_best_practice():
    cfg = AdvisorConfig()
    assert cfg.target_file_bytes(1 * MiB) == pytest.approx(128 * MiB / 0.75)
    assert cfg.target_file_bytes(300 * MiB) == 300 * MiB
    assert cfg.target_file_bytes(4096 * MiB) == 512 * MiB
    small = AdvisorConfig.scaled_to(512 * 1024)  # 512 KiB plays 512 MiB
    assert small.effective_min_file_bytes == pytest.approx(128 * 1024)


# --------------------------------------------------------------------------- warehouse


ROWS_PER_FILE = 2_000


@pytest.fixture(scope="module")
def wh():
    return W.generate(rows=200_000, days=60, seed=0)


@pytest.fixture(scope="module")
def dims(wh):
    return W.dimension_objects(wh)


@pytest.fixture(scope="module")
def sales(wh, catalog):
    return bench.write_table(catalog, "bench.policy_sales", wh.batches("backfill"), None,
                             rows_per_file=ROWS_PER_FILE)


@pytest.fixture(scope="module")
def scaled(sales):
    prof = TableProfile.from_table(sales)
    return lambda **kw: AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()), **kw)


def test_unscaled_guardrails_refuse_to_partition_a_small_table(sales, wh, dims):
    """A ~12 MiB table cannot fill two 128 MiB files: no partition spec is proposed."""
    rec = Advisor(sales, W.workload(wh), table_name="sales", dialect="duckdb", now_ms=0,
                  dimensions=dims).recommend()
    assert all(not c.layout.partition for c in rec.candidates)
    assert any("no partitioning" in n for n in rec.notes)


def test_time_workload_gets_partition_only_and_fine_grains_are_rejected(sales, wh, dims, scaled, catalog):
    rec = Advisor(sales, W.workload(wh), table_name="sales", dialect="duckdb", now_ms=0,
                  dimensions=dims, config=scaled()).recommend()
    assert rec.action == CHANGE, rec.explain()
    assert rec.layout.kind == "partition", rec.explain()
    assert rec.layout.partition[0].column in ("event_ts", "event_date", "sold_date_sk")
    # hour(event_ts) would make ~1,440 partitions of ~140 rows: rejected for file size.
    hour = [r for r in rec.rejected_partitions if str(r.field) == "hour(event_ts)"]
    assert hour and "under" in hour[0].reason
    assert rec.partition_sizing is not None and rec.partition_sizing.acceptable(scaled())
    assert "partition files:" in rec.explain()
    # Ground truth: the partitioned table, physically written, prunes as predicted ...
    phys = bench.write_table(catalog, "bench.policy_part", wh.batches("backfill"),
                             rec.layout, rows_per_file=ROWS_PER_FILE)
    wl = Workload.from_sql(W.workload(wh), "sales", phys.schema(), dialect="duckdb", dimensions=dims)
    truth = bench.measure_pruning(phys, wl)
    w = np.array([s.weight for s in wl.scans])
    got = float((w * (1 - truth.bytes_fraction)).sum() / w.sum())
    assert rec.best.replay.bytes_skipped == pytest.approx(got, abs=0.03)


def test_star_joins_partition_first_then_sort(sales, wh, dims, scaled):
    joins = [(q, w) for n, q, w in W.templated(wh) if n in ("date_join", "item_join", "vip_semijoin")]
    rec = Advisor(sales, joins, table_name="sales", dialect="duckdb", now_ms=0, dimensions=dims,
                  config=scaled()).recommend()
    assert rec.action == CHANGE and rec.layout.partition, rec.explain()
    assert rec.layout.kind in ("partition", "partition+sort")
    assert rec.partition_only is not None and rec.partition_only.verified is not None
    if rec.layout.kind == "partition+sort":
        # the sort must have earned its keep over partitioning alone, by the margin
        assert rec.best.score - rec.baseline.benefit > 1.1 * (rec.partition_only.score - rec.baseline.benefit) - 1e-9
        assert "staged rollout" in rec.explain()


def test_write_heavy_streaming_allows_partitioning_but_not_sorting(wh, dims, catalog):
    """Writes heavy enough to rule out sorts still leave partitioning on the table."""
    table = bench.write_table(catalog, "bench.policy_stream", wh.batches("streaming"), None,
                              rows_per_file=ROWS_PER_FILE)
    prof = TableProfile.from_table(table)
    cfg = AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()))
    eligible = sum(w for _, w in W.workload(wh))
    # choose weights so write intensity lands between the partition and sort gates
    target_wi = 0.25
    scale = (prof.bytes_written(30) / prof.total_bytes) / target_wi / eligible
    sql = [(q, w * scale) for q, w in W.workload(wh)]
    rec = Advisor(table, sql, table_name="sales", dialect="duckdb", now_ms=int(time.time() * 1000),
                  dimensions=dims, config=cfg).recommend()
    assert rec.write_intensity == pytest.approx(target_wi, rel=0.05)
    assert any("rules out" in n and "sort" in n for n in rec.notes), rec.explain()
    assert rec.action != CHANGE or rec.layout.kind == "partition", rec.explain()
