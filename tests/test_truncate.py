"""``truncate`` partitions on strings (by prefix) and decimals (by unscaled width).

SKUs are a two-letter prefix (144 of them) and six digits. Prefix filters (``LIKE 'AB%'``)
and SKU ranges should partition on ``truncate[2](sku)``: longer prefixes make partitions too
small for the file-size check. Decimal prices filtered by ranges get ``truncate[w](price)``,
``w`` counted in the unscaled value as Iceberg defines it. Both are written physically and
measured.
"""

from __future__ import annotations

import decimal

import numpy as np
import pyarrow as pa
import pytest

from auto_iceberg_partitioner import Advisor, AdvisorConfig, Layout, PartitionFieldSpec, TableProfile, Workload, bench, ddl
from auto_iceberg_partitioner.advisor import CHANGE
from auto_iceberg_partitioner.transforms import apply_transform

ROWS = 200_000
ROWS_PER_FILE = 2_000
LETTERS = "ABCDEFGHJKLM"


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    prefix = rng.integers(0, len(LETTERS) ** 2, ROWS)
    sku = [f"{LETTERS[p // 12]}{LETTERS[p % 12]}{n:06d}" for p, n in zip(prefix, rng.integers(0, 10**6, ROWS))]
    cents = rng.integers(0, 1_000_000, ROWS)
    return pa.table({
        "id": pa.array(np.arange(ROWS), pa.int64()),
        "sku": pa.array(sku, pa.string()),
        "price": pa.array([decimal.Decimal(int(c)).scaleb(-2) for c in cents], pa.decimal128(12, 2)),
        "qty": pa.array(rng.integers(1, 10, ROWS), pa.int32()),
    })


@pytest.fixture(scope="module")
def table(catalog, data):
    # ingestion order random with respect to sku and price: no pruning today
    return bench.write_table(catalog, "bench.trunc", [data], None, rows_per_file=ROWS_PER_FILE)


@pytest.fixture(scope="module")
def cfg(table):
    prof = TableProfile.from_table(table)
    return AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()))


def measured(t, sql) -> float:
    wl = Workload.from_sql(sql, "t", t.schema(), dialect="duckdb")
    truth = bench.measure_pruning(t, wl)
    w = np.array([s.weight for s in wl.scans])
    return float((w * (1 - truth.bytes_fraction)).sum() / w.sum())


def test_string_truncate_partitions_by_prefix(table, cfg, catalog, data):
    sql = [f"SELECT sum(qty) FROM t WHERE sku LIKE '{a}{b}%'" for a, b in ("AB", "CD", "JK", "MA")]
    sql += ["SELECT count(*) FROM t WHERE sku BETWEEN 'BA000000' AND 'BC999999'"]
    rec = Advisor(table, sql, table_name="t", dialect="duckdb", now_ms=0, config=cfg).recommend()
    assert rec.action == CHANGE, rec.explain()
    assert [str(p) for p in rec.layout.partition] == ["truncate(2, sku)"], rec.explain()
    assert rec.layout.kind == "partition"
    rejected = {r.field for r in rec.rejected_partitions}
    assert {"truncate(8, sku)", "truncate(3, sku)"} <= rejected  # too fine for healthy files
    phys = bench.write_table(catalog, "bench.trunc_sku", [data], rec.layout, rows_per_file=ROWS_PER_FILE)
    got = measured(phys, sql)
    assert got > 0.9
    assert rec.best.replay.bytes_skipped == pytest.approx(got, abs=0.01)
    assert "ADD PARTITION FIELD truncate(2, sku);" in " ".join(rec.to_sql("spark", "db.t"))


def test_decimal_truncate_uses_the_unscaled_width(table, cfg, catalog, data):
    sql = [f"SELECT count(*) FROM t WHERE price BETWEEN {lo}.00 AND {lo + 150}.00" for lo in (100, 2500, 7000, 9100)]
    rec = Advisor(table, sql, table_name="t", dialect="duckdb", now_ms=0, config=cfg).recommend()
    assert rec.action == CHANGE, rec.explain()
    (pf,) = rec.layout.partition
    assert pf.column == "price" and pf.transform.startswith("truncate["), rec.explain()
    width = int(pf.transform[len("truncate["):-1])
    # ~100 partitions of a 10,000.00 range: about 100.00 wide, i.e. ~10,000 unscaled
    assert 2_000 <= width <= 50_000
    phys = bench.write_table(catalog, "bench.trunc_price", [data], rec.layout, rows_per_file=ROWS_PER_FILE)
    got = measured(phys, sql)
    assert got > 0.85
    assert rec.best.replay.bytes_skipped == pytest.approx(got, abs=0.01)


def test_decimal_truncate_transform_matches_iceberg():
    from pyiceberg.types import DecimalType

    t = DecimalType(12, 2)
    v = np.array([123.45, 0.99, -0.01, 99.99])
    # Iceberg: truncate on the unscaled value, floor towards negative infinity
    np.testing.assert_allclose(apply_transform("truncate[1000]", v, t), [120.0, 0.0, -10.0, 90.0])


def test_string_truncate_ddl():
    lay = Layout((PartitionFieldSpec("sku", "truncate[2]"),))
    assert ddl.spark_sql("db.t", Layout(), lay, rewrite=False) == [
        "ALTER TABLE db.t ADD PARTITION FIELD truncate(2, sku);"]
    assert "partitioning = ARRAY['truncate(sku, 2)']" in ddl.trino_sql("db.t", Layout(), lay, rewrite=False)[0]
