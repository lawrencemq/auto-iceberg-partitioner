"""Confirm-or-deny tests against independent ground truth.

* Replay of real manifests == pyiceberg's own scan planner (pruning semantics).
* Sample selectivity == DuckDB exact counts; bounds selectivity is close.
* Shadow verification predictions ~= pruning of the layout physically written to Iceberg.
"""

from __future__ import annotations

import numpy as np
import pytest

from auto_iceberg_partitioner import Layout, PartitionFieldSpec, SortSpec, Workload, bench
from auto_iceberg_partitioner.metadata import TableProfile
from auto_iceberg_partitioner.replay import replay
from auto_iceberg_partitioner.selectivity import BoundsSelectivity, SampleSelectivity
from auto_iceberg_partitioner.simulate import Sample, simulate_layout

LAYOUTS = [
    Layout(sort=SortSpec(("l_shipdate",))),
    Layout(sort=SortSpec(("l_shipmode", "l_receiptdate"))),
    Layout((PartitionFieldSpec("l_shipdate", "month"),), None),
    Layout((PartitionFieldSpec("l_shipdate", "month"),), SortSpec(("l_shipmode",))),
    Layout((PartitionFieldSpec("l_shipmode"),), SortSpec(("l_shipdate",))),
    Layout((PartitionFieldSpec("l_orderkey", "bucket[16]"),), SortSpec(("l_shipdate",))),
    Layout((PartitionFieldSpec("l_quantity", "truncate[10]"),), None),
    Layout(sort=SortSpec(("l_shipdate", "l_quantity"), "zorder")),
]

POINT_LOOKUPS = [
    f"SELECT * FROM lineitem WHERE l_orderkey = {k}" for k in (1, 7, 4242, 100_000, 599_975)
] + ["SELECT * FROM lineitem WHERE l_orderkey IN (3, 33, 333, 3333)"]


def _colprojs(profile, workload):
    return np.array([profile.colproj(s) for s in workload.scans])


def _with_lookups(table, tpch_sql):
    return Workload.from_sql(tpch_sql + POINT_LOOKUPS, "lineitem", table.schema(), dialect="duckdb")


@pytest.mark.parametrize("layout", [None] + LAYOUTS, ids=lambda l: str(l) if l else "unclustered")
def test_replay_matches_pyiceberg_planner(layout, lineitem, materialize, tpch_sql):
    table = lineitem if layout is None else materialize(layout)
    wl = _with_lookups(table, tpch_sql)
    profile = TableProfile.from_table(table)
    ours = replay(wl, profile.files, _colprojs(profile, wl))
    truth = bench.measure_pruning(table, wl)
    np.testing.assert_allclose(ours.bytes_fraction, truth.bytes_fraction, atol=1e-12)
    np.testing.assert_array_equal(ours.files_read, truth.files_read)


def test_profile_reads_layout_metadata(materialize):
    layout = Layout((PartitionFieldSpec("l_shipdate", "month"),), SortSpec(("l_shipmode",)))
    profile = TableProfile.from_table(materialize(layout))
    assert profile.current_layout == layout
    assert profile.layout_changes == 0
    assert profile.observed_rows_per_file and profile.observed_rows_per_file > 100


def test_sample_selectivity_is_exact_on_full_sample(lineitem, lineitem_workload, tpch):
    profile = TableProfile.from_table(lineitem)
    cols = list(lineitem_workload.column_frequency())
    sample = Sample.from_table(profile, cols, max_bytes=float("inf"), max_rows=10**9)
    assert sample.num_rows == profile.total_rows and sample.fraction == 1.0
    est = SampleSelectivity(sample)
    checked = 0
    for scan in lineitem_workload.scans:
        for col in scan.filtered_columns:
            ps = scan.predicates_on(col)
            exact = bench.exact_selectivity(tpch, "lineitem", ps, profile.types)
            assert est.selectivity(ps) == pytest.approx(exact, abs=1e-12), [str(p) for p in ps]
            checked += 1
    assert checked > 30


def test_bounds_selectivity_is_close_for_ranges(lineitem, lineitem_workload, tpch):
    profile = TableProfile.from_table(lineitem)
    est = BoundsSelectivity(profile.files)
    errors = []
    for scan in lineitem_workload.scans:
        ps = scan.predicates_on("l_shipdate")
        if ps:
            exact = bench.exact_selectivity(tpch, "lineitem", ps, profile.types)
            errors.append(abs(est.selectivity(ps) - exact))
    assert errors and max(errors) < 0.05


@pytest.mark.parametrize("fraction, min_r2", [(1.0, 0.99), (0.25, 0.98), (0.10, 0.97)])
def test_shadow_verification_predicts_physical_pruning(fraction, min_r2, lineitem, materialize, tpch_sql):
    """The paper's Figure 9: verifier vs. post-clustering pruning (paper reports R^2 = 0.998)."""
    profile = TableProfile.from_table(lineitem)
    wl = _with_lookups(lineitem, tpch_sql)
    wl.scans = [s for s in wl.scans if s.predicates]
    cols = sorted({c for L in LAYOUTS for c in L.columns} | set(wl.column_frequency()))
    sample = Sample.from_table(profile, cols, profile.total_bytes * fraction, 10**9, seed=7)
    rpf = profile.rows_per_file()
    predicted, observed, sparse = [], [], []
    for layout in LAYOUTS:
        files, info = simulate_layout(sample, layout, profile.types, rpf, profile.bytes_per_row)
        predicted.append(replay(wl, files, _colprojs(profile, wl)).bytes_fraction)
        observed.append(bench.measure_pruning(materialize(layout), wl).bytes_fraction)
        sparse.append(info.low_density)
    r2 = bench.r_squared(np.concatenate(observed), np.concatenate(predicted))
    assert r2 >= min_r2, r2
    # aggregate bytes skipped per layout within 2 points; 4 when the sample is too sparse
    # for full-size shadow files (the advisor reports this case in its notes)
    for p, o, layout, low in zip(predicted, observed, LAYOUTS, sparse):
        assert abs(p.mean() - o.mean()) < (0.04 if low else 0.02), layout
