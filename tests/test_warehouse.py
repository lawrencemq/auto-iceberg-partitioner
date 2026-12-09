"""A type-diverse retail warehouse, ingested three ways (backfill, batch, streaming).

Every check compares the library against something it does not control: pyiceberg's own scan
planner, DuckDB's exact counts and joins, or the layout physically written to Iceberg.
"""

from __future__ import annotations

import time

import numpy as np
import pyarrow as pa
import pytest
from pyiceberg import types as T
from pyiceberg.expressions import AlwaysTrue
from pyiceberg.io.pyarrow import ArrowScan

from auto_iceberg_partitioner import (
    Advisor,
    AdvisorConfig,
    Layout,
    PartitionFieldSpec,
    SortSpec,
    TableProfile,
    Workload,
    bench,
)
from auto_iceberg_partitioner import warehouse as W
from auto_iceberg_partitioner.advisor import CHANGE, KEEP
from auto_iceberg_partitioner.predicates import scan_expression
from auto_iceberg_partitioner.replay import replay
from auto_iceberg_partitioner.selectivity import SampleSelectivity
from auto_iceberg_partitioner.simulate import Sample, simulate_layout

ROWS_PER_FILE = 2_000  # compacted file size for this small warehouse
STREAM_ROWS_PER_FILE = 200  # an uncompacted micro-batch sink writes ~10x smaller files
STATIC = 0  # now_ms: the load is outside the 30-day window (no ongoing writes)
JOIN_TEMPLATES = ("date_join", "item_join", "vip_semijoin")


@pytest.fixture(scope="module")
def wh():
    return W.generate(rows=200_000, days=60, seed=0)


@pytest.fixture(scope="module")
def dims(wh):
    return W.dimension_objects(wh)


@pytest.fixture(scope="module")
def wh_sql(wh):
    return W.workload(wh, variants=3, seed=0)


@pytest.fixture(scope="module")
def wh_tables(wh, catalog):
    """``sales`` as each ingestion mode leaves it."""
    out = {}
    for mode in W.INGESTION_MODES:
        ident = f"bench.sales_{mode}"
        rpf = STREAM_ROWS_PER_FILE if mode == "streaming" else ROWS_PER_FILE
        table = bench.write_table(catalog, ident, wh.batches(mode), None, rows_per_file=rpf)
        if mode == "streaming":
            # The table's target size is the compacted size; the sink just never reaches it.
            bpr = TableProfile.from_table(table).bytes_per_row
            with table.transaction() as tx:
                tx.set_properties({"write.target-file-size-bytes": str(int(ROWS_PER_FILE * bpr))})
            table = catalog.load_table(ident)
        out[mode] = table
    return out


@pytest.fixture(scope="module")
def wh_materialize(wh, catalog):
    cache = {}

    def _write(layout, rows_per_file=ROWS_PER_FILE):
        key = (layout.key, int(rows_per_file))
        if key not in cache:
            ident = f"bench.sales_l{len(cache)}"
            cache[key] = bench.write_table(catalog, ident, wh.batches("backfill"), layout,
                                           rows_per_file=rows_per_file)
        return cache[key]

    return _write


def _workload(table, sql, dims=None):
    return Workload.from_sql(list(sql), "sales", table.schema(), dialect="duckdb", dimensions=dims)


def _weighted_skipped(truth, wl):
    """Bytes skipped, weighted by query frequency (as ReplayResult.bytes_skipped)."""
    w = np.array([s.weight for s in wl.scans])
    return float((w * (1 - truth.bytes_fraction)).sum() / w.sum())


def _colprojs(profile, wl):
    return np.array([profile.colproj(s) for s in wl.scans])


def _templates(sql):
    """Template name of each query (W.workload keeps W.templated's order)."""
    return [name for name, _, _ in W.templated(W.generate(rows=10, days=60), variants=3)]


# --------------------------------------------------------------------------- data types


def test_schema_covers_iceberg_primitives(wh_tables):
    types = {type(f.field_type) for f in wh_tables["backfill"].schema().fields}
    want = {T.LongType, T.IntegerType, T.DateType, T.TimestamptzType, T.TimeType, T.DecimalType,
            T.FloatType, T.DoubleType, T.BooleanType, T.StringType, T.UUIDType}
    assert want <= types, want - types


def test_every_template_yields_pruning_predicates(wh_tables, wh_sql, dims):
    wl = _workload(wh_tables["backfill"], wh_sql, dims)
    assert not wl.skipped and len(wl.scans) == len(wh_sql)
    by_name = dict(zip(_templates(wh_sql), wl.scans))
    for name, scan in by_name.items():
        assert scan.predicates, name
        assert bool(scan.dynamic_columns) == (name in JOIN_TEMPLATES), name
    assert by_name["date_join"].dynamic_columns == {"sold_date_sk"}
    assert by_name["item_join"].dynamic_columns == {"item_sk"}
    assert by_name["vip_semijoin"].dynamic_columns == {"customer_sk"}
    # Without dimension data a join's filter is invisible to the fact table.
    blind = dict(zip(_templates(wh_sql), _workload(wh_tables["backfill"], wh_sql).scans))
    assert all(not blind[n].predicates for n in JOIN_TEMPLATES)


TYPE_LAYOUTS = [
    Layout((PartitionFieldSpec("is_return"),), SortSpec(("event_ts",))),  # boolean identity
    Layout((PartitionFieldSpec("event_ts", "day"),), None),  # timestamptz -> day
    Layout((PartitionFieldSpec("event_ts", "hour"),), None),  # timestamptz -> hour
    Layout((PartitionFieldSpec("event_date", "month"),), SortSpec(("store_id",))),  # date -> month
    Layout((PartitionFieldSpec("session_id", "bucket[16]"),), SortSpec(("event_date",))),  # uuid bucket
    Layout((PartitionFieldSpec("channel", "bucket[4]"),), SortSpec(("local_time",))),  # string bucket, time
    Layout((PartitionFieldSpec("amount", "truncate[50000]"),), None),  # decimal truncate
    Layout((PartitionFieldSpec("customer_sk", "truncate[2000]"),), SortSpec(("weight",))),  # long truncate, float
    Layout(sort=SortSpec(("promo_code", "discount"))),  # nullable string, double
    Layout(sort=SortSpec(("event_ts", "store_id"), "zorder")),
]


@pytest.mark.parametrize("mode", W.INGESTION_MODES)
def test_replay_matches_planner_per_ingestion_mode(mode, wh_tables, wh_sql, dims):
    table = wh_tables[mode]
    wl = _workload(table, wh_sql, dims)
    profile = TableProfile.from_table(table)
    ours = replay(wl, profile.files, _colprojs(profile, wl))
    truth = bench.measure_pruning(table, wl)
    np.testing.assert_allclose(ours.bytes_fraction, truth.bytes_fraction, atol=1e-12)
    np.testing.assert_array_equal(ours.files_read, truth.files_read)


@pytest.mark.parametrize("layout", TYPE_LAYOUTS, ids=str)
def test_replay_matches_planner_per_type_layout(layout, wh_materialize, wh_sql, dims):
    """Partition pruning on uuid/string buckets, decimal/long truncation, timestamptz hours, ..."""
    table = wh_materialize(layout)
    wl = _workload(table, wh_sql, dims)
    profile = TableProfile.from_table(table)
    assert profile.current_layout.partition == layout.partition
    ours = replay(wl, profile.files, _colprojs(profile, wl))
    truth = bench.measure_pruning(table, wl)
    np.testing.assert_allclose(ours.bytes_fraction, truth.bytes_fraction, atol=1e-12)
    np.testing.assert_array_equal(ours.files_read, truth.files_read)


def test_sample_selectivity_matches_duckdb_for_every_type(wh, wh_tables, wh_sql, dims):
    table = wh_tables["batch"]
    wl = _workload(table, wh_sql, dims)
    profile = TableProfile.from_table(table)
    sample = Sample.from_table(profile, list(wl.column_frequency()), float("inf"), 10**9)
    assert sample.num_rows == profile.total_rows
    est = SampleSelectivity(sample)
    con = wh.duckdb()
    checked = set()
    for scan in wl.scans:
        for col in scan.filtered_columns:
            ps = scan.predicates_on(col)
            exact = bench.exact_selectivity(con, "sales", ps, profile.types)
            assert est.selectivity(ps) == pytest.approx(exact, abs=1e-12), [str(p) for p in ps]
            checked.add(type(profile.types[col]).__name__)
    assert {"UUIDType", "TimestamptzType", "TimeType", "DecimalType", "FloatType", "DoubleType",
            "BooleanType", "StringType", "DateType", "IntegerType", "LongType"} <= checked


def test_shadow_verification_across_types(wh_tables, wh_materialize, wh_sql, dims):
    """Predicted (simulated from a 25% sample) vs physically realized pruning, every layout."""
    table = wh_tables["backfill"]
    profile = TableProfile.from_table(table)
    wl = _workload(table, wh_sql, dims)
    cols = sorted({c for L in TYPE_LAYOUTS for c in L.columns} | set(wl.column_frequency()))
    sample = Sample.from_table(profile, cols, profile.total_bytes * 0.25, 10**9, seed=3)
    predicted, observed = [], []
    for layout in TYPE_LAYOUTS:
        files, info = simulate_layout(sample, layout, profile.types, ROWS_PER_FILE, profile.bytes_per_row)
        p = replay(wl, files, _colprojs(profile, wl)).bytes_fraction
        o = bench.measure_pruning(wh_materialize(layout), wl).bytes_fraction
        assert abs(p.mean() - o.mean()) < (0.05 if info.low_density else 0.03), layout
        predicted.append(p)
        observed.append(o)
    r2 = bench.r_squared(np.concatenate(observed), np.concatenate(predicted))
    assert r2 >= 0.95, r2


# --------------------------------------------------------------------------- ingestion modes


def _time_scans(table, wh_sql):
    wl = _workload(table, wh_sql)
    keep = [n == "recent_revenue" for n in _templates(wh_sql)]
    wl.scans = [s for s, k in zip(wl.scans, keep) if k]
    return wl


def test_ingestion_order_determines_baseline_time_pruning(wh_tables, wh_sql):
    skipped = {m: 1 - bench.measure_pruning(t, _time_scans(t, wh_sql)).bytes_fraction.mean()
               for m, t in wh_tables.items()}
    assert skipped["backfill"] < 0.05  # shuffled load: every file spans the whole range
    assert skipped["batch"] > 0.9  # one append per day: time-clustered for free
    assert skipped["streaming"] > 0.85  # arrival order, blurred by late events
    assert skipped["streaming"] < skipped["batch"]


def test_streaming_small_files_are_detected(wh_tables):
    profiles = {m: TableProfile.from_table(t) for m, t in wh_tables.items()}
    assert profiles["streaming"].has_small_files()
    assert not profiles["batch"].has_small_files() and not profiles["backfill"].has_small_files()
    assert profiles["streaming"].num_files > 5 * profiles["batch"].num_files
    # Candidates are simulated at the compaction target, not at the tiny observed size.
    s = profiles["streaming"]
    assert s.rows_per_file() == pytest.approx(s.target_rows_per_file)
    assert s.rows_per_file() > 5 * s.observed_rows_per_file


def test_streaming_recommendation_predicts_compacted_layout(wh_tables, wh_materialize, wh_sql, dims):
    table = wh_tables["streaming"]
    rec = Advisor(table, wh_sql, table_name="sales", dialect="duckdb", now_ms=STATIC,
                  dimensions=dims).recommend()
    assert any(n.startswith("small files") for n in rec.notes)
    assert rec.action == CHANGE and "event_ts" in rec.layout.columns[:1] + rec.layout.columns
    rpf = TableProfile.from_table(table).rows_per_file()
    realized = wh_materialize(rec.layout, rows_per_file=rpf)
    wl = _workload(realized, wh_sql, dims)
    got = _weighted_skipped(bench.measure_pruning(realized, wl), wl)
    assert rec.best.replay.bytes_skipped == pytest.approx(got, abs=0.03)
    # Compacted files really are near the size the advisor assumed.
    observed = TableProfile.from_table(realized).observed_rows_per_file
    assert 0.5 * rpf < observed < 2 * rpf


def test_batch_ingestion_already_clustered_keeps_layout(wh_tables, wh_sql, dims):
    rec = Advisor(wh_tables["batch"], wh_sql, table_name="sales", dialect="duckdb", now_ms=STATIC,
                  dimensions=dims).recommend()
    assert rec.action == KEEP, rec.explain()


def test_backfill_recommends_time_clustering(wh_tables, wh_sql, dims):
    rec = Advisor(wh_tables["backfill"], wh_sql, table_name="sales", dialect="duckdb", now_ms=STATIC,
                  dimensions=dims).recommend()
    assert rec.action == CHANGE and rec.layout.columns[0] in ("event_ts", "event_date", "sold_date_sk")
    assert rec.best.replay.bytes_skipped > rec.baseline.bytes_skipped + 0.3


def test_write_intensity_gates_streaming_table(wh_tables, wh_sql, dims):
    """A light workload over a table still being written: rewriting would never pay off."""
    table = wh_tables["streaming"]
    light = [(q, w / 100) for q, w in wh_sql]
    now = int(time.time() * 1000)
    rec = Advisor(table, light, table_name="sales", dialect="duckdb", now_ms=now, dimensions=dims,
                  config=AdvisorConfig()).recommend()
    assert rec.action != CHANGE, rec.explain()
    assert rec.write_intensity > 0


# --------------------------------------------------------------------------- joins


def _join_sql(wh_sql):
    return [(q, w) for (q, w), n in zip(wh_sql, _templates(wh_sql)) if n in JOIN_TEMPLATES]


def _pruned_sales(table, scan):
    expr = scan_expression(scan.predicates, TableProfile.from_table(table).types)
    tasks = list(table.scan(row_filter=expr).plan_files())
    data = ArrowScan(table.metadata, table.io, table.schema(), AlwaysTrue()).to_table(tasks)
    return data, len(tasks)


@pytest.mark.parametrize("name", JOIN_TEMPLATES)
def test_dynamic_filters_never_change_join_results(name, wh, wh_materialize, wh_sql, dims):
    """Reading only the files the dynamic filter keeps gives exactly the full join's answer."""
    table = wh_materialize(Layout(sort=SortSpec(("sold_date_sk", "item_sk"), "zorder")))
    total = TableProfile.from_table(table).num_files
    pruned_any = False
    for (q, _), n in zip(wh_sql, _templates(wh_sql)):
        if n != name:
            continue
        scan = Workload.from_sql([q], "sales", table.schema(), dialect="duckdb", dimensions=dims).scans[0]
        data, read = _pruned_sales(table, scan)
        pruned_any |= read < total
        full = sorted(wh.duckdb().execute(q).fetchall())
        part = sorted(wh.duckdb(sales=data).execute(q).fetchall())
        assert part == full, q
    assert pruned_any or name == "vip_semijoin"


def test_dimension_aware_advisor_beats_dimension_blind(wh_tables, wh_materialize, wh_sql, dims):
    """Star-join workload: filters live on dimensions. Only the dimension-aware advisor sees them."""
    table = wh_tables["backfill"]
    sql = _join_sql(wh_sql)
    aware = Advisor(table, sql, table_name="sales", dialect="duckdb", now_ms=STATIC,
                    dimensions=dims).recommend()
    blind = Advisor(table, sql, table_name="sales", dialect="duckdb", now_ms=STATIC).recommend()
    assert blind.action == KEEP
    assert aware.action == CHANGE
    assert set(aware.layout.columns) & {"sold_date_sk", "item_sk"}
    # Ground truth: join queries' fact-table bytes on each physically written layout.
    wl = _workload(table, sql, dims)
    base = bench.measure_pruning(table, wl).bytes_fraction.mean()
    after = bench.measure_pruning(wh_materialize(aware.layout), _workload(table, sql, dims))
    assert after.bytes_fraction.mean() < base - 0.3
    assert aware.best.replay.bytes_skipped == pytest.approx(_weighted_skipped(after, wl), abs=0.03)


def test_join_results_identical_on_all_ingestion_modes(wh, wh_tables, wh_sql):
    """Same rows regardless of ingestion history (sanity check of the generator and writer)."""
    q = _join_sql(wh_sql)[0][0]
    want = sorted(wh.duckdb().execute(q).fetchall())
    for mode, table in wh_tables.items():
        data = table.scan().to_arrow()
        assert sorted(wh.duckdb(sales=data).execute(q).fetchall()) == want, mode
