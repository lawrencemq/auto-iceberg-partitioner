"""End-to-end advisor behaviour on TPC-H, checked against physically materialized layouts."""

from __future__ import annotations

import pytest
from pyiceberg.table import StaticTable

from auto_iceberg_partitioner import (
    Advisor,
    AdvisorConfig,
    FeedbackStore,
    Layout,
    PartitionFieldSpec,
    SortSpec,
    Workload,
    bench,
)
from auto_iceberg_partitioner.advisor import CHANGE, KEEP, REMOVE_CLUSTERING
from auto_iceberg_partitioner.ddl import spark_sql, trino_sql

# Each query runs daily over the 30-day window; now_ms=0 places the table's data load
# outside the window (a table that is no longer being written).
DAILY = 30
STATIC = 0


@pytest.fixture(scope="module")
def daily_sql(tpch_sql):
    return [(q, DAILY) for q in tpch_sql]


@pytest.fixture(scope="module")
def lineitem_rec(lineitem, daily_sql):
    return Advisor(lineitem, daily_sql, table_name="lineitem", dialect="duckdb", now_ms=STATIC).recommend()


def _skipped(table, sql):
    """Mean fraction of bytes skipped over all lineitem scans (as the advisor reports it)."""
    wl = Workload.from_sql([q for q, _ in sql], "lineitem", table.schema(), dialect="duckdb")
    return 1 - bench.measure_pruning(table, wl).bytes_fraction.mean()


def test_lineitem_matches_or_beats_expert_key(lineitem_rec, materialize, daily_sql):
    """Paper Table 2: the expert key for lineitem is l_shipdate."""
    rec = lineitem_rec
    assert rec.action == CHANGE and rec.verified
    assert "l_shipdate" in rec.layout.columns
    expert = Layout(sort=SortSpec(("l_shipdate",)))
    anchor = next(c for c in rec.candidates if c.layout == expert)
    assert anchor.verified is not None and rec.best.score >= anchor.verified
    # Ground truth: the recommended layout, physically written, prunes at least as well.
    got = _skipped(materialize(rec.layout), daily_sql)
    want = _skipped(materialize(expert), daily_sql)
    assert got >= want - 0.01
    # ...and the verifier predicted what was realized.
    assert rec.best.replay.bytes_skipped == pytest.approx(got, abs=0.02)


def test_orders_recommends_orderdate(orders, daily_sql):
    rec = Advisor(orders, daily_sql, table_name="orders", dialect="duckdb", now_ms=STATIC).recommend()
    assert rec.action == CHANGE
    assert rec.layout.columns[0] == "o_orderdate"


def test_no_thrash_once_applied(lineitem_rec, materialize, daily_sql):
    applied = materialize(lineitem_rec.layout)
    again = Advisor(applied, daily_sql, table_name="lineitem", dialect="duckdb", now_ms=STATIC).recommend()
    assert again.action == KEEP, again.explain()
    # Bytes skipped, not "scans saved": the rewrite changes each column's compressed share of
    # the table (sorted columns compress better), which reweights ColProj.
    assert again.baseline.bytes_skipped == pytest.approx(lineitem_rec.best.replay.bytes_skipped, abs=0.02)


def test_clustering_cost_gates_small_workloads(lineitem, tpch_sql):
    """One run per query, with the whole table freshly written: clustering doesn't pay."""
    rec = Advisor(lineitem, tpch_sql, table_name="lineitem", dialect="duckdb").recommend()
    assert rec.action == KEEP
    assert any("does not pay" in n for n in rec.notes)


def test_write_heavy_table_drops_ordering(materialize, tpch_sql):
    table = materialize(Layout(sort=SortSpec(("l_shipdate",))))
    cfg = AdvisorConfig(write_intensity_threshold=1e-4)
    rec = Advisor(table, tpch_sql, table_name="lineitem", dialect="duckdb", config=cfg).recommend()
    assert rec.action == REMOVE_CLUSTERING
    assert rec.to_sql("spark") == ["ALTER TABLE lineitem WRITE UNORDERED;"]


def test_heuristic_only_mode(lineitem, daily_sql):
    rec = Advisor(lineitem, daily_sql, table_name="lineitem", dialect="duckdb", now_ms=STATIC).recommend(
        verify=False
    )
    assert not rec.verified and rec.action == CHANGE
    assert "l_shipdate" in rec.layout.columns
    assert any("heuristic estimates only" in n for n in rec.notes)


def test_static_table_from_metadata_file(lineitem, daily_sql):
    static = StaticTable.from_metadata(lineitem.metadata_location)
    rec = Advisor(static, daily_sql, table_name="lineitem", dialect="duckdb", now_ms=STATIC).recommend(verify=False)
    assert rec.action == CHANGE


def test_feedback_correction_closes_the_gap(lineitem, daily_sql, tmp_path):
    store = FeedbackStore(tmp_path / "feedback.json")
    adv = Advisor(lineitem, daily_sql, table_name="lineitem", dialect="duckdb", now_ms=STATIC, feedback=store)
    first = adv.recommend()
    verified = {c.layout.key: c.verified for c in first.candidates if c.verified is not None}
    assert verified and store.verified_before(adv.profile.table_uuid)
    second = Advisor(lineitem, daily_sql, table_name="lineitem", dialect="duckdb", now_ms=STATIC,
                     feedback=FeedbackStore(tmp_path / "feedback.json")).recommend()
    n = len(adv.workload)
    for c in second.candidates:
        # Eq. 4 with delta from Eq. 6 reproduces the verified value (unless clamped to [-1, 1])
        if c.layout.key in verified and abs(verified[c.layout.key] - c.heuristic) / n <= 1:
            assert c.adjusted == pytest.approx(verified[c.layout.key], rel=1e-9)


def test_explain_and_sql(lineitem_rec):
    text = lineitem_rec.explain()
    assert "Recommendation: CHANGE" in text and "Baseline" in text
    assert lineitem_rec.to_sql("spark") and lineitem_rec.to_sql("trino")


def test_ddl_rendering():
    cur = Layout((PartitionFieldSpec("d", "day"),), None)
    new = Layout((PartitionFieldSpec("d", "month"), PartitionFieldSpec("id", "bucket[16]")), SortSpec(("a", "b")))
    assert spark_sql("db.t", cur, new, rewrite=True) == [
        "ALTER TABLE db.t DROP PARTITION FIELD days(d);",
        "ALTER TABLE db.t ADD PARTITION FIELD months(d);",
        "ALTER TABLE db.t ADD PARTITION FIELD bucket(16, id);",
        "ALTER TABLE db.t WRITE ORDERED BY a, b;",
        "CALL system.rewrite_data_files(table => 'db.t', strategy => 'sort', "
        "options => map('rewrite-all', 'true'));",
    ]
    assert trino_sql("db.t", cur, new, rewrite=False) == [
        "ALTER TABLE db.t SET PROPERTIES partitioning = ARRAY['month(d)', 'bucket(id, 16)'], "
        "sorted_by = ARRAY['a', 'b'];"
    ]
    z = Layout((), SortSpec(("a", "b"), "zorder"))
    out = spark_sql("t", Layout(), z, rewrite=False)
    assert out[-1] == "CALL system.rewrite_data_files(table => 't', strategy => 'sort', sort_order => 'zorder(a, b)');"
