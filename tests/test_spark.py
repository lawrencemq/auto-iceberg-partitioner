"""PySpark + Iceberg end to end: Spark writes, the advisor reads, Spark runs the DDL.

Checks that the advisor's model of pruning matches what Spark actually reads:

* static filters: Spark's Iceberg scans read exactly the files pyiceberg's planner keeps;
* joins: Spark's runtime filters prune by *partition values only*. A sort on a join key
  does not help joins on Spark, and ``dynamic_filter_scope="partition"`` predicts that;
* the advisor's Spark DDL runs, and Spark-measured bytes skipped match the prediction.

Skipped without pyspark or Java. The Iceberg Spark runtime jar is fetched from Maven
Central on first use.
"""

from __future__ import annotations

import os
import shutil

import numpy as np
import pytest
import sqlglot

pytest.importorskip("pyspark")
if shutil.which("java") is None:  # pragma: no cover
    pytest.skip("Java is required for PySpark", allow_module_level=True)

from auto_iceberg_partitioner import (  # noqa: E402
    Advisor,
    AdvisorConfig,
    Layout,
    PartitionFieldSpec,
    SortSpec,
    TableProfile,
    Workload,
    bench,
)
from auto_iceberg_partitioner import warehouse as W  # noqa: E402
from auto_iceberg_partitioner.advisor import CHANGE  # noqa: E402
from auto_iceberg_partitioner.replay import replay  # noqa: E402

pytestmark = pytest.mark.spark

TARGET = 200_000  # bytes per Spark data file: ~100 files for the test table


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from auto_iceberg_partitioner.engines import SparkEngine

    try:
        eng = SparkEngine(str(tmp_path_factory.mktemp("spark-warehouse")))
    except Exception as e:  # pragma: no cover - no network for the runtime jar, etc.
        if os.environ.get("AIP_REQUIRE_SPARK"):  # CI: a Spark job that tests nothing must fail
            raise
        pytest.skip(f"Spark with Iceberg unavailable: {e}")
    yield eng
    eng.close()


@pytest.fixture(scope="module")
def wh():
    return W.generate(rows=200_000, days=60, seed=0)


@pytest.fixture(scope="module")
def dims(wh):
    return W.dimension_objects(wh)


@pytest.fixture(scope="module")
def registered(spark, wh):
    for name, data in wh.dimensions.items():
        spark.register(name, data)
    return spark


def to_spark(sql: str) -> str:
    return sqlglot.transpile(sql, read="duckdb", write="spark")[0]


def spark_queries(wh, names=None):
    """The warehouse queries, in Spark SQL. Spark has no TIME type (the engine stores
    ``local_time`` as microseconds), so the time-of-day query is left out."""
    return [(n, to_spark(q), w) for n, q, w in W.templated(wh)
            if (names is None or n in names) and "local_time" not in q]


def spark_workload(wh, names=None):
    return [(q, w) for _, q, w in spark_queries(wh, names)]


def weighted_skipped(wl: Workload, fractions) -> float:
    w = np.array([s.weight for s in wl.scans])
    return float((w * (1 - np.asarray(fractions))).sum() / w.sum())


def test_static_pruning_matches_pyiceberg_planner(registered, wh):
    spark = registered
    layout = Layout((PartitionFieldSpec("event_ts", "day"),), SortSpec(("store_id",)))
    t = spark.write_table("sales_static", wh.batches("backfill"), layout, target_file_bytes=TARGET)
    assert TableProfile.from_table(t).current_layout.partition == layout.partition
    checked = 0
    for name, sql, _ in spark_queries(wh):
        q = sql.replace("sales", "sales_static")
        wl = Workload.from_sql([q], "sales_static", t.schema(), dialect="spark")
        if len(wl) != 1 or wl.scans[0].dynamic_columns:
            continue
        truth = bench.measure_pruning(t, wl)
        m = spark.scan_metrics(q, "sales_static")
        assert m.files_read == int(truth.files_read[0]), (name, q)
        assert m.bytes_fraction == pytest.approx(truth.bytes_fraction[0], abs=1e-9), (name, q)
        checked += 1
    assert checked >= 5


@pytest.mark.parametrize(
    "layout",
    [
        Layout((PartitionFieldSpec("sold_date_sk"),), SortSpec(("item_sk",))),
        Layout(sort=SortSpec(("sold_date_sk", "item_sk"), "zorder")),
    ],
    ids=str,
)
def test_spark_join_pruning_is_partition_only(registered, wh, dims, layout):
    """Spark prunes joined fact files by partition values only; replay with
    ``dynamic_filter_scope="partition"`` predicts it, ``"stats"`` over-predicts sorts."""
    spark = registered
    t = spark.write_table("sales", wh.batches("backfill"), layout, target_file_bytes=TARGET)
    prof = TableProfile.from_table(t)
    sql = spark_workload(wh, ("date_join", "item_join"))
    wl = Workload.from_sql(sql, "sales", t.schema(), dialect="spark", dimensions=dims)
    assert all(s.dynamic_columns for s in wl.scans)
    measured = np.array([spark.scan_metrics(q, "sales").bytes_fraction for q, _ in sql])
    ones = np.ones(len(wl))
    part = replay(wl, prof.files, ones, 0.0, "partition").bytes_fraction
    stats = replay(wl, prof.files, ones, 0.0, "stats").bytes_fraction
    np.testing.assert_allclose(measured, part, atol=1e-9)
    on_sort = [i for i, s in enumerate(wl.scans)
               if not any(pf.column in s.dynamic_columns for pf in layout.partition)]
    assert on_sort, "the layout should leave a join key that is only sorted"
    for i in on_sort:
        assert measured[i] == pytest.approx(1.0)  # Spark: no pruning through the sort ...
        assert stats[i] < 0.9  # ... although file statistics would allow it


def test_advisor_on_spark_drops_sorts_that_only_help_joins(registered, wh, dims):
    spark = registered
    t = spark.write_table("sales", wh.batches("backfill"), None, target_file_bytes=TARGET)
    prof = TableProfile.from_table(t)
    cfg = AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()))
    sql = spark_workload(wh, ("date_join", "item_join", "vip_semijoin"))
    rec = Advisor(t, sql, table_name="sales", dialect="spark", now_ms=0, dimensions=dims,
                  config=cfg).recommend()
    assert rec.action == CHANGE, rec.explain()
    assert rec.layout.kind == "partition", rec.explain()
    assert rec.layout.partition[0].column == "sold_date_sk"
    assert any("partition values only" in n for n in rec.notes)
    stats_rec = Advisor(t, sql, table_name="sales", dialect="spark", now_ms=0, dimensions=dims,
                        config=AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()),
                                                       dynamic_filter_scope="stats")).recommend()
    assert stats_rec.best.replay.bytes_skipped > rec.best.replay.bytes_skipped


def test_advisor_ddl_round_trip_on_spark(registered, wh, dims):
    """Advisor on a Spark-written table -> Spark DDL -> Spark-measured pruning as predicted."""
    spark = registered
    t = spark.write_table("sales_rt", wh.batches("backfill"), None, target_file_bytes=TARGET)
    prof = TableProfile.from_table(t)
    cfg = AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()))
    sql = [(q.replace("sales", "sales_rt"), w) for q, w in spark_workload(wh)]
    rec = Advisor(t, sql, table_name="sales_rt", dialect="spark", now_ms=0, dimensions=dims,
                  config=cfg).recommend()
    assert rec.action == CHANGE, rec.explain()
    assert rec.layout.partition, rec.explain()  # partition first

    stmts = rec.to_sql("spark", spark.qualified("sales_rt"))
    assert any("ADD PARTITION FIELD" in s for s in stmts)
    spark.execute(stmts)
    spark.compact("sales_rt", rec.layout)  # rewrite all files into the new spec
    after = spark.load_table("sales_rt")
    applied = TableProfile.from_table(after).current_layout
    assert [str(p) for p in applied.partition] == [str(p) for p in rec.layout.partition]

    wl = Workload.from_sql(sql, "sales_rt", after.schema(), dialect="spark", dimensions=dims)
    measured = [spark.scan_metrics(q, "sales_rt").bytes_fraction for q, _ in sql]
    assert weighted_skipped(wl, measured) == pytest.approx(rec.best.replay.bytes_skipped, abs=0.05)


def test_hash_distribution_and_compaction_control_file_counts(registered, wh):
    """Spark's write distribution and rewrite_data_files shape the files the advisor sees."""
    spark = registered
    layout = Layout((PartitionFieldSpec("event_ts", "day"),))
    batches = wh.batches("streaming")[:20]
    none = spark.write_table("sales_dist", batches, layout, target_file_bytes=TARGET,
                             compact=False, distribution_mode="none")
    n_none = TableProfile.from_table(none).num_files
    hashed = spark.write_table("sales_dist", batches, layout, target_file_bytes=TARGET,
                               compact=False, distribution_mode="hash")
    n_hash = TableProfile.from_table(hashed).num_files
    assert n_hash <= n_none
    spark.compact("sales_dist", layout)
    compacted = TableProfile.from_table(spark.load_table("sales_dist"))
    assert compacted.num_files <= n_hash
    assert compacted.total_rows == TableProfile.from_table(hashed).total_rows


def test_spark_prunes_joins_and_filters_through_a_two_field_spec(registered, wh, dims):
    """Spark's runtime filters prune by every partition field: a join on the first field and a
    static filter on the second both skip files, as partition-scope replay predicts."""
    spark = registered
    layout = Layout((PartitionFieldSpec("sold_date_sk", "truncate[7]"), PartitionFieldSpec("channel")))
    t = spark.write_table("sales_mf", wh.batches("backfill"), layout, target_file_bytes=TARGET)
    prof = TableProfile.from_table(t)
    assert [str(p) for p in prof.current_layout.partition] == [str(p) for p in layout.partition]
    sql = [(q.replace("sales", "sales_mf"), w) for q, w in spark_workload(wh, ("date_join", "daily_channel"))]
    wl = Workload.from_sql(sql, "sales_mf", t.schema(), dialect="spark", dimensions=dims)
    measured = np.array([spark.scan_metrics(q, "sales_mf").bytes_fraction for q, _ in sql])
    predicted = replay(wl, prof.files, np.ones(len(wl)), 0.0, "partition").bytes_fraction
    np.testing.assert_allclose(measured, predicted, atol=1e-9)
    assert (measured < 0.9).all()


def test_advisor_two_field_spec_round_trip_on_spark(registered, wh, dims):
    """Advisor recommends days(event_date) + channel; Spark runs the DDL and compaction, and
    Spark-measured pruning matches the prediction."""
    spark = registered
    t = spark.write_table("sales_mf_rt", wh.batches("backfill"), None, target_file_bytes=TARGET)
    prof = TableProfile.from_table(t)
    cfg = AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()))
    sql = [(q.replace("sales", "sales_mf_rt"), w) for q, w in spark_workload(wh, ("daily_channel",))]
    rec = Advisor(t, sql, table_name="sales_mf_rt", dialect="spark", now_ms=0, dimensions=dims,
                  config=cfg).recommend()
    assert rec.action == CHANGE, rec.explain()
    assert [str(p) for p in rec.layout.partition] == ["day(event_date)", "channel"], rec.explain()

    stmts = rec.to_sql("spark", spark.qualified("sales_mf_rt"))
    assert sum("ADD PARTITION FIELD" in s for s in stmts) == 2
    spark.execute(stmts)
    spark.compact("sales_mf_rt", rec.layout)
    after = spark.load_table("sales_mf_rt")
    applied = TableProfile.from_table(after).current_layout
    assert [str(p) for p in applied.partition] == ["day(event_date)", "channel"]

    wl = Workload.from_sql(sql, "sales_mf_rt", after.schema(), dialect="spark", dimensions=dims)
    measured = [spark.scan_metrics(q, "sales_mf_rt").bytes_fraction for q, _ in sql]
    assert weighted_skipped(wl, measured) == pytest.approx(rec.best.replay.bytes_skipped, abs=0.02)


MOR = {"write.delete.mode": "merge-on-read", "write.update.mode": "merge-on-read"}


def test_merge_on_read_delete_files_are_profiled(registered, wh, dims):
    """Spark writes positional delete files; the profile counts them, live rows match Spark,
    the sample drops deleted rows, and the baseline pays for reading the deletes."""
    from auto_iceberg_partitioner.simulate import Sample

    spark = registered
    full = spark.qualified("sales_mor")
    spark.write_table("sales_mor", wh.batches("backfill"), None, target_file_bytes=TARGET, properties=MOR)
    spark.spark.sql(f"DELETE FROM {full} WHERE channel = 'phone'")
    spark.spark.sql(f"DELETE FROM {full} WHERE store_id <= 5")
    t = spark.load_table("sales_mor")
    prof = TableProfile.from_table(t)

    n_delete_files = spark.spark.sql(f"SELECT count(*) FROM {full}.delete_files").collect()[0][0]
    live = spark.spark.sql(f"SELECT count(*) FROM {full}").collect()[0][0]
    assert n_delete_files > 0
    assert prof.deletes.position_files == n_delete_files
    assert prof.total_rows == pytest.approx(live)
    assert prof.files.total_rows == wh.sales.num_rows  # data files still hold every row
    assert prof.total_bytes < prof.files.total_bytes  # live bytes exclude deleted rows

    sample = Sample.from_table(prof, ["event_ts", "channel", "store_id"], float("inf"), 10**9)
    assert sample.num_rows == live
    assert "phone" not in set(sample.columns["channel"].tolist())

    sql = spark_workload(wh, ("daily_channel",))
    wl = Workload.from_sql(sql, "sales_mor", t.schema(), dialect="spark")
    base = replay(wl, prof.files, np.ones(len(wl)))
    clean = replay(wl, TableProfile.from_table(
        spark.write_table("sales_cow", wh.batches("backfill"), None, target_file_bytes=TARGET)).files,
        np.ones(len(wl)))
    assert (base.bytes_fraction > clean.bytes_fraction).all()  # deletes cost every scan

    cfg = AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()))
    rec = Advisor(t, sql, table_name="sales_mor", dialect="spark", now_ms=0, config=cfg).recommend()
    assert any("merge-on-read" in n and "delete files" in n for n in rec.notes), rec.explain()


def test_nested_fields_on_spark(registered):
    """Spark records min/max for struct children, so a sort on ``payload.user_id`` prunes;
    the advisor's DDL on a nested field runs, and Spark-measured pruning matches replay."""
    from test_nested import events

    spark = registered
    data = events()
    layout = Layout((PartitionFieldSpec("payload.ts", "day"),), SortSpec(("payload.user_id",)))
    t = spark.write_table("events_nested", [data], layout, target_file_bytes=8_000)
    prof = TableProfile.from_table(t)
    assert [str(p) for p in prof.current_layout.partition] == ["day(payload.ts)"]
    assert np.isfinite(prof.files.lo["payload.user_id"]).all()  # Spark writes nested stats
    sql = ["SELECT count(*) FROM events_nested WHERE payload.user_id BETWEEN 100 AND 140",
           "SELECT count(*) FROM events_nested WHERE payload.ts >= TIMESTAMP '2026-01-20 00:00:00'"]
    wl = Workload.from_sql(sql, "events_nested", t.schema(), dialect="spark")
    measured = np.array([spark.scan_metrics(q, "events_nested").bytes_fraction for q in sql])
    np.testing.assert_allclose(measured, replay(wl, prof.files, np.ones(2)).bytes_fraction, atol=1e-9)
    assert measured[0] < 0.5 and measured[1] < 0.7, measured  # the nested sort and partition both prune

    base = spark.write_table("events_nested_rt", [data], None, target_file_bytes=40_000)
    bprof = TableProfile.from_table(base)
    cfg = AdvisorConfig.scaled_to(bprof.full_file_bytes(bprof.rows_per_file()))
    q = [(s.replace("events_nested", "events_nested_rt"), 1.0) for s in sql]
    rec = Advisor(base, q, table_name="events_nested_rt", dialect="spark", now_ms=0, config=cfg).recommend()
    assert rec.action == CHANGE, rec.explain()
    assert all(c.startswith("payload.") for c in rec.layout.columns), rec.explain()
    spark.execute(rec.to_sql("spark", spark.qualified("events_nested_rt")))
    spark.compact("events_nested_rt", rec.layout)
    after = spark.load_table("events_nested_rt")
    assert [str(p) for p in TableProfile.from_table(after).current_layout.partition] == \
        [str(p) for p in rec.layout.partition]
    wl2 = Workload.from_sql(q, "events_nested_rt", after.schema(), dialect="spark")
    got = weighted_skipped(wl2, [spark.scan_metrics(s, "events_nested_rt").bytes_fraction for s, _ in q])
    assert got == pytest.approx(rec.best.replay.bytes_skipped, abs=0.03)


def test_row_groups_of_spark_files(registered):
    """Footers of Spark-written files map to Iceberg field ids; replay with them equals
    pyarrow's own row-group filter on the same files."""
    from test_row_groups import SQL, data as rg_data

    from auto_iceberg_partitioner.rowgroups import read_row_groups

    spark = registered
    data = rg_data.__wrapped__()
    t = spark.write_table("rg_sorted", [data], Layout((), SortSpec(("customer_id",))),
                          target_file_bytes=400_000,
                          properties={"write.parquet.row-group-size-bytes": "60000",
                                      "write.parquet.page-row-limit": "200"})
    prof = TableProfile.from_table(t)
    rg = read_row_groups(t, prof.tasks, prof.files, prof.columns)
    assert rg.read_files == prof.num_files and rg.mean_per_file > 2, rg.mean_per_file
    sql = [s.replace(" t ", " rg_sorted ") for s in SQL]
    wl = Workload.from_sql(sql, "rg_sorted", t.schema(), dialect="spark")
    prof.files.row_groups = rg
    ours = replay(wl, prof.files, np.ones(len(wl))).bytes_fraction
    np.testing.assert_allclose(ours, bench.measure_row_groups(t, wl).bytes_fraction, atol=1e-9)
    assert ours[0] < 0.5 * spark.scan_metrics(sql[0], "rg_sorted").bytes_fraction


def test_latency_and_calibration_on_spark(registered):
    """The timing helpers run end to end on Spark: a rewritten copy reads what the advisor
    predicted, and calibration yields positive cost factors that plug into AdvisorConfig."""
    from test_row_groups import SQL, data as rg_data

    from auto_iceberg_partitioner.latency import calibrate, compare_latency

    spark = registered
    data = rg_data.__wrapped__()
    spark.write_table("lat", [data], None, target_file_bytes=400_000)
    base = spark.load_table("lat")
    prof = TableProfile.from_table(base)
    cfg = AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()))
    sql = [s.replace(" t ", " lat ") for s in SQL]
    rec = Advisor(base, sql, table_name="lat", dialect="spark", now_ms=0, config=cfg).recommend()
    assert rec.action == CHANGE, rec.explain()
    cmp = compare_latency(spark, "lat", rec.layout, sql, repeats=1, warmup=1, recommendation=rec)
    assert len(cmp.before) == len(cmp.after) == len(sql)
    assert all(t.seconds > 0 for t in cmp.before + cmp.after)
    # the workload total, what the advisor optimizes (Spark's file splits vary run to run)
    assert cmp.measured_bytes_fraction.mean() == pytest.approx(cmp.predicted_bytes_fraction.mean(), abs=0.04)
    assert "| **workload** |" in cmp.table()
    assert TableProfile.from_table(spark.load_table("lat")).current_layout.is_trivial  # original untouched

    cal = calibrate(spark, "lat", [Layout((PartitionFieldSpec("ts", "month"),)),
                                   Layout((), SortSpec(("customer_id",)))],
                    repeats=1, small_files=40)
    assert set(cal.factors) == {"partition_cost_factor", "sort_cost_factor", "file_open_cost"}
    assert all(v >= 0 for v in cal.factors.values()) and cal.scan_seconds > 0
    tuned = cal.apply(cfg)
    assert tuned.sort_cost_factor == cal.factors["sort_cost_factor"] and tuned.file_size_scale == cfg.file_size_scale
    assert "full scan" in cal.describe()
