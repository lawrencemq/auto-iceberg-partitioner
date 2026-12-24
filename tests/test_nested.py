"""Nested (struct) columns: parsing, profiling, sampling, partitioning and DDL.

Filters such as ``payload.user_id = 42`` or ``e.payload.geo.city = 'sf'`` resolve to the
dotted leaf path. Iceberg can partition and sort on struct children; list and map elements
are out of scope. pyiceberg's writer records no min/max for nested fields, so on these
tables nested columns prune through partitions only, and the advisor says so; Spark writes
nested statistics (``test_spark.py``).
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
from pyiceberg.schema import Schema
from pyiceberg.types import LongType, NestedField, StringType, StructType, TimestamptzType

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
from auto_iceberg_partitioner.advisor import CHANGE
from auto_iceberg_partitioner.simulate import Sample

SCHEMA = Schema(
    NestedField(1, "id", LongType()),
    NestedField(2, "payload", StructType(
        NestedField(3, "user_id", LongType()),
        NestedField(4, "geo", StructType(NestedField(5, "city", StringType()))),
    )),
)
N = 60_000
ROWS_PER_FILE = 1_000
START_US = 1767225600 * 10**6  # 2026-01-01


def events(seed=0) -> pa.Table:
    rng = np.random.default_rng(seed)
    ts = pa.array(np.sort(rng.integers(0, 30 * 86_400 * 10**6, N)) + START_US, pa.timestamp("us", tz="UTC"))
    geo = pa.StructArray.from_arrays([pa.array(rng.choice(["nyc", "sf", "la", "sea"], N))], ["city"])
    payload = pa.StructArray.from_arrays(
        [pa.array(rng.integers(0, 5_000, N), pa.int64()), ts, geo], ["user_id", "ts", "geo"])
    return pa.table({"id": pa.array(rng.permutation(N), pa.int64()), "payload": payload})


@pytest.mark.parametrize("dialect", ["spark", "trino", "duckdb"])
@pytest.mark.parametrize(
    "sql, preds, projected",
    [
        ("SELECT id FROM t WHERE payload.user_id = 3", ["payload.user_id = 3.0"], {"id", "payload.user_id"}),
        ("SELECT id FROM t e WHERE e.payload.user_id IN (1, 2)", ["payload.user_id in [1.0, 2.0]"],
         {"id", "payload.user_id"}),
        ("SELECT id FROM t e WHERE e.payload.geo.city LIKE 'ab%'", ["payload.geo.city starts_with 'ab'"],
         {"id", "payload.geo.city"}),
        ("SELECT payload FROM t WHERE id = 1", ["id = 1.0"], {"id", "payload.user_id", "payload.geo.city"}),
        ("SELECT payload.geo FROM t WHERE payload.geo.city = 'sf'", ["payload.geo.city = 'sf'"],
         {"payload.geo.city"}),
    ],
)
def test_struct_paths_resolve(sql, preds, projected, dialect):
    (scan,) = Workload.from_sql([sql], "t", SCHEMA, dialect=dialect).scans
    assert [str(p) for p in scan.predicates] == preds
    assert set(scan.projected_columns) == projected


def test_alias_matching_a_struct_name_is_not_confused():
    """``payload.user_id`` with a table aliased ``payload``: the alias wins only if the path
    after it is a column; here it is not, so the struct path is used."""
    (scan,) = Workload.from_sql(["SELECT 1 FROM t payload WHERE payload.user_id = 1"], "t", SCHEMA,
                                dialect="spark").scans
    assert [str(p) for p in scan.predicates] == ["payload.user_id = 1.0"]


@pytest.fixture(scope="module")
def data():
    return events()


@pytest.fixture(scope="module")
def table(catalog, data):
    return bench.write_table(catalog, "bench.nested", [data], None, rows_per_file=ROWS_PER_FILE)


def test_profile_and_sample_reach_struct_leaves(table):
    prof = TableProfile.from_table(table)
    assert {"id", "payload.user_id", "payload.ts", "payload.geo.city"} <= set(prof.columns)
    sample = Sample.from_table(prof, ["payload.ts", "payload.geo.city"], float("inf"), 10**9)
    assert sample.num_rows == N
    assert set(sample.columns["payload.geo.city"].tolist()) == {"nyc", "sf", "la", "sea"}


def test_advisor_partitions_on_a_nested_field(table, catalog, data):
    prof = TableProfile.from_table(table)
    cfg = AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()))
    sql = [f"SELECT count(*) FROM t WHERE payload.ts >= TIMESTAMP '2026-01-{d:02d} 00:00:00+00:00' "
           f"AND payload.ts < TIMESTAMP '2026-01-{d + 3:02d} 00:00:00+00:00'" for d in (2, 9, 17, 25)]
    sql += ["SELECT count(*) FROM t WHERE payload.geo.city = 'sea'"]
    rec = Advisor(table, sql, table_name="t", dialect="spark", now_ms=0, config=cfg).recommend()
    assert rec.action == CHANGE, rec.explain()
    assert any(pf.column == "payload.ts" for pf in rec.layout.partition), rec.explain()
    assert any("no file statistics for" in n and "payload.ts" in n for n in rec.notes), rec.explain()
    phys = bench.write_table(catalog, "bench.nested_rec", [data], rec.layout, rows_per_file=ROWS_PER_FILE)
    assert TableProfile.from_table(phys).current_layout.partition == rec.layout.partition
    wl = Workload.from_sql(sql, "t", phys.schema(), dialect="spark")
    truth = bench.measure_pruning(phys, wl)
    w = np.array([s.weight for s in wl.scans])
    got = float((w * (1 - truth.bytes_fraction)).sum() / w.sum())
    assert got > 0.6
    assert rec.best.replay.bytes_skipped == pytest.approx(got, abs=0.02)


def test_ddl_for_nested_fields():
    lay = Layout((PartitionFieldSpec("payload.ts", "day"),), SortSpec(("payload.user_id",)))
    spark = ddl.spark_sql("db.t", Layout(), lay, rewrite=False)
    assert spark == ["ALTER TABLE db.t ADD PARTITION FIELD days(payload.ts);",
                     "ALTER TABLE db.t WRITE ORDERED BY payload.user_id;"]


def test_no_zorder_on_nested_fields():
    """Iceberg's Spark z-order rewrite fails on struct fields: only linear sorts are proposed."""
    from auto_iceberg_partitioner.candidates import ColumnScore, sort_candidates

    scores = [ColumnScore(c, 1, 1) for c in ("payload.user_id", "payload.ts", "id", "store")]
    sorts = sort_candidates(scores, AdvisorConfig())
    z = [s for s in sorts if s.strategy == "zorder"]
    assert z and all("." not in c for s in z for c in s.columns)
    assert any(s.columns == ("payload.user_id", "payload.ts") for s in sorts)  # linear still offered
