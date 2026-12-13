"""Secondary engines: DuckDB (always) and Trino (only with ``AIP_TRINO_URI``)."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("duckdb")

from auto_iceberg_partitioner import AdvisorConfig, Layout, PartitionFieldSpec, TableProfile, Workload, bench  # noqa: E402
from auto_iceberg_partitioner import warehouse as W  # noqa: E402
from auto_iceberg_partitioner.engines import DuckDBEngine, Engine, ScanMetrics  # noqa: E402


@pytest.fixture(scope="module")
def wh():
    return W.generate(rows=50_000, days=30, seed=1)


def test_engine_registry_and_scopes():
    from auto_iceberg_partitioner.engines import SparkEngine, TrinoEngine

    assert issubclass(DuckDBEngine, Engine) and issubclass(TrinoEngine, Engine)
    assert SparkEngine.dynamic_filter_scope == "partition"
    assert DuckDBEngine.dynamic_filter_scope == TrinoEngine.dynamic_filter_scope == "stats"
    assert AdvisorConfig().dynamic_scope_for("spark") == "partition"
    assert AdvisorConfig().dynamic_scope_for("duckdb") == "stats"
    assert AdvisorConfig(dynamic_filter_scope="stats").dynamic_scope_for("spark") == "stats"
    with pytest.raises(ValueError):
        AdvisorConfig(dynamic_filter_scope="bogus").dynamic_scope_for(None)
    m = ScanMetrics(files_read=3, files_skipped=7, bytes_read=30.0, total_bytes=100.0)
    assert m.total_files == 10 and m.bytes_fraction == pytest.approx(0.3)


def test_duckdb_engine_metrics_match_planner(tmp_path, wh):
    with DuckDBEngine(str(tmp_path)) as eng:
        for name, data in wh.dimensions.items():
            eng.register(name, data)
        layout = Layout((PartitionFieldSpec("sold_date_sk"),))
        t = eng.write_table("sales", wh.batches("backfill"), layout, rows_per_file=1_000)
        assert TableProfile.from_table(t).current_layout.partition == layout.partition
        dims = list(eng.dimensions.values())
        for name, sql, _ in W.templated(wh):
            if name not in ("date_join", "recent_revenue", "store_day"):
                continue
            wl = Workload.from_sql([sql], "sales", t.schema(), dialect="duckdb", dimensions=dims)
            truth = bench.measure_pruning(t, wl)
            m = eng.scan_metrics(sql, "sales")
            assert m.files_read == int(truth.files_read[0])
            assert m.bytes_fraction == pytest.approx(truth.bytes_fraction[0])
        moved = eng.apply("sales", Layout((PartitionFieldSpec("event_ts", "day"),)))
        assert [str(p) for p in TableProfile.from_table(moved).current_layout.partition] == ["day(event_ts)"]


@pytest.mark.trino
@pytest.mark.skipif(not os.environ.get("AIP_TRINO_URI"), reason="set AIP_TRINO_URI to a Trino server")
def test_trino_round_trip(wh):  # pragma: no cover - needs a Trino server with an Iceberg catalog
    from pyiceberg.catalog import load_catalog

    from auto_iceberg_partitioner.engines import TrinoEngine

    cat = load_catalog(os.environ.get("AIP_TRINO_PYICEBERG_CATALOG", "default"))
    schema = os.environ.get("AIP_TRINO_SCHEMA", "bench")
    with TrinoEngine(lambda n: cat.load_table(f"{schema}.{n}"), schema=schema) as eng:
        t = eng.write_table("sales_small", wh.sales.slice(0, 5_000),
                            Layout((PartitionFieldSpec("event_ts", "day"),)))
        assert TableProfile.from_table(t).num_files > 0
        m = eng.scan_metrics("SELECT count(*) FROM sales_small WHERE event_ts >= TIMESTAMP '2024-01-10 00:00:00 UTC'",
                             "sales_small")
        assert 0.0 <= m.bytes_fraction <= 1.0
