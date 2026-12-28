"""Multi-field partition specs, e.g. ``PARTITIONED BY (days(event_date), channel)``.

A second partition field only splits partitions further, so two-field specs are built from
fields that pass the file-size guardrails on their own, sized on the *joint* distribution of
their values, and coarsened until the joint partitions are healthy again. End-to-end checks
write the recommended spec with DuckDB/pyiceberg and compare predicted with measured pruning.

File-size thresholds are scaled to the test table (``AdvisorConfig.scaled_to``), as in
``test_layout_policy.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from auto_iceberg_partitioner import (
    Advisor,
    AdvisorConfig,
    Layout,
    PartitionFieldSpec,
    SortSpec,
    TableProfile,
    Workload,
    bench,
    ddl,
)
from auto_iceberg_partitioner import warehouse as W
from auto_iceberg_partitioner.advisor import CHANGE
from auto_iceberg_partitioner.candidates import (
    PartitionCandidate,
    generate_layouts,
    spec_partition_bytes,
    spec_str,
)
from auto_iceberg_partitioner.replay import replay
from auto_iceberg_partitioner.selectivity import BoundsSelectivity, SampleSelectivity
from auto_iceberg_partitioner.simulate import Sample, simulate_layout

ROWS_PER_FILE = 2_000
F = PartitionFieldSpec


@pytest.fixture(scope="module")
def wh():
    return W.generate(rows=200_000, days=60, seed=0)


@pytest.fixture(scope="module")
def dims(wh):
    return W.dimension_objects(wh)


@pytest.fixture(scope="module")
def sales(wh, catalog):
    return bench.write_table(catalog, "bench.mf_sales", wh.batches("backfill"), None,
                             rows_per_file=ROWS_PER_FILE)


@pytest.fixture(scope="module")
def prof(sales):
    return TableProfile.from_table(sales)


@pytest.fixture(scope="module")
def cfg(prof):
    return AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()))


@pytest.fixture(scope="module")
def full_sample(prof):
    cols = ["event_ts", "event_date", "channel", "store_id", "sold_date_sk"]
    return Sample.from_table(prof, cols, float("inf"), 10**9)


def queries(wh, *names):
    return [(q, w) for n, q, w in W.templated(wh) if n in names]


def measured_skipped(table, sql, dims) -> float:
    wl = Workload.from_sql(sql, "sales", table.schema(), dialect="duckdb", dimensions=dims)
    truth = bench.measure_pruning(table, wl)
    w = np.array([s.weight for s in wl.scans])
    return float((w * (1 - truth.bytes_fraction)).sum() / w.sum())


# --------------------------------------------------------------------------- sizing


def test_joint_sizing_follows_the_data_not_the_product(prof, full_sample):
    """``event_date`` is the day of ``event_ts``: the pair has 60 partitions, not 60 x 60."""
    est = SampleSelectivity(full_sample)
    pair, src = spec_partition_bytes((F("event_ts", "day"), F("event_date", "day")), prof, est)
    single, _ = spec_partition_bytes((F("event_ts", "day"),), prof, est)
    assert src == "sample"
    assert len(pair) == len(single) == 60
    np.testing.assert_allclose(np.sort(pair), np.sort(single))
    assert pair.sum() == pytest.approx(prof.total_bytes)

    # Independent columns multiply: 60 days x 4 channels.
    indep, _ = spec_partition_bytes((F("event_date", "day"), F("channel")), prof, est)
    assert len(indep) == 240
    # Skew is kept: the 5% 'phone' channel makes the smallest partitions.
    assert indep.min() < 0.3 * np.median(indep)


def test_bounds_sizing_without_a_sample_multiplies_field_counts(prof):
    est = BoundsSelectivity(prof.files)
    b, src = spec_partition_bytes((F("event_date", "day"), F("store_id", "truncate[10]")), prof, est)
    assert src == "bounds"
    assert len(b) == 60 * 6  # store_id spans 1..50: 49 / 10 + 1 ranges of width 10
    assert b.sum() == pytest.approx(prof.total_bytes)


# --------------------------------------------------------------------------- candidates


def test_identity_fields_are_dropped_from_the_sort_of_every_partition_field():
    pc = PartitionCandidate((F("event_date", "day"), F("channel")), 240)
    layouts = generate_layouts([pc], [SortSpec(("channel", "store_id"), "zorder")], AdvisorConfig())
    with_sort = [L for L in layouts if L.partition and L.sort is not None]
    assert [str(L) for L in with_sort] == ["partition by [day(event_date), channel] sort by [store_id]"]


def test_pairs_are_built_only_from_healthy_fields(sales, wh, dims, cfg):
    rec = Advisor(sales, queries(wh, "daily_channel", "lunch_rush"), table_name="sales",
                  dialect="duckdb", now_ms=0, dimensions=dims, config=cfg).recommend()
    specs = {spec_str(c.layout.partition) for c in rec.candidates if len(c.layout.partition) == 2}
    assert specs, rec.explain()
    assert "day(event_date), channel" in specs
    # hour(event_ts) and finer grains fail alone, so they never appear in a pair.
    assert not any("hour(" in s for s in specs)
    rejected_alone = {r.field for r in rec.rejected_partitions if len(r.fields) == 1}
    for s in specs:
        assert not any(f in rejected_alone for f in s.split(", "))


def test_pairs_coarsen_until_healthy_and_report_rejections(sales, wh, dims, cfg):
    """50 stores x 60 days is ~67 rows a partition: too small. The advisor coarsens the date
    (day -> month) instead of giving up on the store field."""
    rec = Advisor(sales, queries(wh, "store_day"), table_name="sales", dialect="duckdb",
                  now_ms=0, dimensions=dims, config=cfg).recommend()
    pairs = [c.layout for c in rec.candidates if len(c.layout.partition) == 2]
    assert any(spec_str(L.partition) == "month(event_date), store_id" for L in pairs), rec.explain()
    assert not any(spec_str(L.partition) == "day(event_date), store_id" for L in pairs)
    rejected_pairs = [r for r in rec.rejected_partitions if len(r.fields) == 2]
    assert rejected_pairs and all("under" in r.reason for r in rejected_pairs), rec.explain()
    assert rec.action == CHANGE
    assert rec.partition_sizing is not None and rec.partition_sizing.acceptable(cfg)


def test_single_field_only_when_configured(sales, wh, dims, prof):
    cfg1 = AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()), max_partition_fields=1)
    rec = Advisor(sales, queries(wh, "daily_channel"), table_name="sales", dialect="duckdb",
                  now_ms=0, dimensions=dims, config=cfg1).recommend()
    assert all(len(c.layout.partition) <= 1 for c in rec.candidates)


# --------------------------------------------------------------------------- simulation


def test_simulated_files_carry_every_partition_field(prof, full_sample):
    layout = Layout((F("event_date", "day"), F("channel")))
    files, _ = simulate_layout(full_sample, layout, prof.types, ROWS_PER_FILE, prof.bytes_per_row)
    assert set(files.partitioned) >= {"event_date", "channel"}
    assert files.partitioned["event_date"].all() and files.partitioned["channel"].all()
    # A partition holds one day and one channel: no file spans two of either.
    lo, hi = files.lo["channel"], files.hi["channel"]
    assert (lo == hi).all()


@pytest.mark.parametrize(
    "names, expected",
    [
        (("daily_channel",), "day(event_date), channel"),
        # month(event_date), store_id skips 99.0%, day(event_date) alone 98.3%: within the
        # simplicity tolerance, so the single field wins.
        (("store_day",), "day(event_date)"),
        (("daily_channel", "store_day"), "day(event_date), channel"),
    ],
)
def test_multi_field_recommendation_matches_physical_pruning(wh, dims, sales, cfg, catalog, names, expected):
    """The recommendation, physically written, prunes as predicted; a two-field spec beats
    each of its fields on its own."""
    sql = queries(wh, *names)
    rec = Advisor(sales, sql, table_name="sales", dialect="duckdb", now_ms=0, dimensions=dims,
                  config=cfg).recommend()
    assert rec.action == CHANGE, rec.explain()
    assert spec_str(rec.layout.partition) == expected, rec.explain()
    assert rec.layout.kind == "partition"
    tag = "_".join(names)
    phys = bench.write_table(catalog, f"bench.mf_{tag}", wh.batches("backfill"), rec.layout,
                             rows_per_file=ROWS_PER_FILE)
    applied = TableProfile.from_table(phys).current_layout
    assert [str(p) for p in applied.partition] == [str(p) for p in rec.layout.partition]
    got = measured_skipped(phys, sql, dims)
    assert rec.best.replay.bytes_skipped == pytest.approx(got, abs=0.01)

    if len(rec.layout.partition) < 2:
        verified_pairs = [c for c in rec.candidates if len(c.layout.partition) == 2 and c.verified is not None]
        assert verified_pairs, "the pair was considered and verified, then lost to one field"
        return
    for pf in rec.layout.partition:  # each field alone prunes less
        alone = bench.write_table(catalog, f"bench.mf_{tag}_{pf.column}", wh.batches("backfill"),
                                  Layout((pf,)), rows_per_file=ROWS_PER_FILE)
        assert measured_skipped(alone, sql, dims) < got


def test_replayed_spec_prunes_each_field_independently(wh, dims, catalog):
    """Iceberg prunes a two-field spec on either field: a query on only the second field
    still skips files."""
    layout = Layout((F("event_date", "month"), F("channel")))
    t = bench.write_table(catalog, "bench.mf_either", wh.batches("backfill"), layout,
                          rows_per_file=ROWS_PER_FILE)
    sql = ["SELECT count(*) FROM sales WHERE channel = 'phone'",
           "SELECT count(*) FROM sales WHERE event_date >= DATE '2026-02-15'"]
    wl = Workload.from_sql(sql, "sales", t.schema(), dialect="duckdb")
    prof = TableProfile.from_table(t)
    ours = replay(wl, prof.files, np.ones(len(wl)))
    truth = bench.measure_pruning(t, wl)
    np.testing.assert_array_equal(ours.files_read, truth.files_read)
    assert (truth.bytes_fraction < 0.9).all()


# --------------------------------------------------------------------------- DDL


def test_ddl_for_multi_field_specs():
    cur = Layout((F("event_ts", "month"),))
    new = Layout((F("event_ts", "day"), F("customer_id", "bucket[16]")), SortSpec(("store_id",)))
    spark = ddl.spark_sql("db.sales", cur, new, rewrite=False)
    assert spark[:3] == [
        "ALTER TABLE db.sales DROP PARTITION FIELD months(event_ts);",
        "ALTER TABLE db.sales ADD PARTITION FIELD days(event_ts);",
        "ALTER TABLE db.sales ADD PARTITION FIELD bucket(16, customer_id);",
    ]
    trino = ddl.trino_sql("db.sales", cur, new, rewrite=False)
    assert "partitioning = ARRAY['day(event_ts)', 'bucket(customer_id, 16)']" in trino[0]
    # Keeping one field of the current spec only adds the other.
    keep = Layout((F("event_ts", "month"), F("channel")))
    assert ddl.spark_sql("db.sales", cur, keep, rewrite=False) == [
        "ALTER TABLE db.sales ADD PARTITION FIELD channel;"]


# --------------------------------------------------------------------------- Spark join scope


def test_join_filters_are_tested_on_partition_values_not_file_bounds():
    """Spark's runtime filter sees a file's partition value only: with truncate[7](k), a file
    holding k in 8..9 is read for a join key of 12, because its partition (7..13) admits 12."""
    from pyiceberg import types as T

    from auto_iceberg_partitioner.metadata import FileSet
    from auto_iceberg_partitioner.model import Predicate
    from auto_iceberg_partitioner.predicates import partition_value_mask, predicate_file_mask

    files = FileSet(rows=np.full(3, 10), bytes=np.full(3, 100.0), types={"k": T.IntegerType()})
    files.lo["k"], files.hi["k"] = np.array([8.0, 15.0, 0.0]), np.array([9.0, 20.0, 6.0])
    files.nulls["k"] = np.zeros(3, dtype=np.int64)
    files.partitioned["k"] = np.array([True, True, False])
    files.partition_transforms[("k", "truncate[7]")] = np.array([True, True, False])
    p = Predicate("k", "in", (12.0,))
    assert predicate_file_mask(p, files).tolist() == [False, False, False]  # file statistics
    assert partition_value_mask(p, files).tolist() == [True, False, True]  # partition values
    between = Predicate("k", "between", (14.0, 30.0))
    assert partition_value_mask(between, files).tolist() == [False, True, True]


# --------------------------------------------------------------------------- three fields


@pytest.fixture(scope="module")
def three_way(catalog):
    import datetime as dt

    import pyarrow as pa

    n = 300_000
    rng = np.random.default_rng(5)
    start = dt.date(2026, 1, 1).toordinal()
    days = rng.integers(0, 240, n)  # late-arriving data: ingestion order says nothing about d
    data = pa.table({
        "d": pa.array([dt.date.fromordinal(start + int(x)) for x in days], pa.date32()),
        "region": pa.array(np.array(["na", "eu", "apac", "latam", "mea", "anz"])[rng.integers(0, 6, n)]),
        "tier": pa.array(np.array(["free", "basic", "plus", "pro", "ent"])[rng.integers(0, 5, n)]),
        "amount": pa.array(rng.gamma(2.0, 20.0, n)),
    })
    t = bench.write_table(catalog, "bench.three", [data], None, rows_per_file=ROWS_PER_FILE)
    sql = [f"SELECT sum(amount) FROM t WHERE d >= DATE '2026-{m:02d}-01' AND d < DATE '2026-{m + 2:02d}-01' "
           f"AND region IN ('{r1}', '{r2}') AND tier = '{tier}'"
           for m, r1, r2, tier in ((1, "na", "eu", "pro"), (3, "apac", "mea", "free"),
                                   (5, "latam", "anz", "plus"), (6, "eu", "apac", "ent"))]
    return data, t, sql


def test_three_field_specs_when_allowed(three_way, catalog):
    data, t, sql = three_way
    prof = TableProfile.from_table(t)
    base = prof.full_file_bytes(prof.rows_per_file())
    two = Advisor(t, sql, table_name="t", dialect="duckdb", now_ms=0,
                  config=AdvisorConfig.scaled_to(base)).recommend()
    assert len(two.layout.partition) <= 2, two.explain()  # the default cap
    three = Advisor(t, sql, table_name="t", dialect="duckdb", now_ms=0,
                    config=AdvisorConfig.scaled_to(base, max_partition_fields=3)).recommend()
    assert three.action == CHANGE, three.explain()
    assert {pf.column for pf in three.layout.partition} == {"d", "region", "tier"}, three.explain()
    assert three.partition_sizing.acceptable(AdvisorConfig.scaled_to(base))
    # every smaller spec it contains was verified, and it beat them by more than the tolerance
    verified = {spec_str(c.layout.partition): c.verified for c in three.candidates
                if c.layout.sort is None and c.verified is not None}
    best_two = max(v for k, v in verified.items() if k.count(",") == 1)
    assert three.best.verified > best_two * 1.02

    phys = bench.write_table(catalog, "bench.three_rec", [data], three.layout, rows_per_file=ROWS_PER_FILE)
    wl = Workload.from_sql(sql, "t", phys.schema(), dialect="duckdb")
    truth = bench.measure_pruning(phys, wl)
    got = float(1 - truth.bytes_fraction.mean())
    assert three.best.replay.bytes_skipped == pytest.approx(got, abs=0.01)
    assert got > two.best.replay.bytes_skipped + 0.03
    assert sum("ADD PARTITION FIELD" in s for s in three.to_sql("spark", "db.t")) == 3
