"""Shared DuckDB / TPC-H / Iceberg fixtures.

Scale factor comes from ``AIP_TPCH_SF`` (default 0.1, about 600k lineitem rows).
"""

from __future__ import annotations

import os

import pytest

duckdb = pytest.importorskip("duckdb")

from auto_iceberg_partitioner import Workload, bench  # noqa: E402

SF = float(os.environ.get("AIP_TPCH_SF", "0.1"))
FILES_PER_TABLE = 150


@pytest.fixture(scope="session")
def tpch():
    try:
        return bench.tpch_connection(SF)
    except Exception as e:  # pragma: no cover - offline environments
        pytest.skip(f"DuckDB tpch extension unavailable: {e}")


@pytest.fixture(scope="session")
def catalog(tmp_path_factory):
    return bench.sql_catalog(str(tmp_path_factory.mktemp("warehouse")))


@pytest.fixture(scope="session")
def tpch_sql(tpch):
    return bench.tpch_workload(tpch, variants=5, seed=0)


@pytest.fixture(scope="session")
def lineitem_data(tpch):
    return bench.fetch_arrow(tpch, "SELECT * FROM lineitem")


@pytest.fixture(scope="session")
def orders_data(tpch):
    return bench.fetch_arrow(tpch, "SELECT * FROM orders")


def target_size(data) -> int:
    """pyiceberg sizes files by in-memory bytes; this yields roughly FILES_PER_TABLE files."""
    return max(1, data.nbytes // FILES_PER_TABLE)


@pytest.fixture(scope="session")
def lineitem(catalog, lineitem_data, tpch):
    """Lineitem in dbgen order (by l_orderkey): dates are scattered across files."""
    return bench.write_table(catalog, "bench.lineitem", lineitem_data, None, target_size(lineitem_data), tpch)


@pytest.fixture(scope="session")
def orders(catalog, orders_data, tpch):
    return bench.write_table(catalog, "bench.orders", orders_data, None, target_size(orders_data), tpch)


@pytest.fixture(scope="session")
def lineitem_workload(lineitem, tpch_sql):
    return Workload.from_sql(tpch_sql, "lineitem", lineitem.schema(), dialect="duckdb")


@pytest.fixture
def materialize(catalog, lineitem_data, tpch):
    """Physically write lineitem in a given layout; cached per layout."""
    cache = {}

    def _write(layout, data=None, name=None):
        data = lineitem_data if data is None else data
        key = (name or "lineitem", layout.key if layout else "-")
        if key not in cache:
            ident = f"bench.{name or 'li'}_{abs(hash(key)) % 10**10}"
            cache[key] = bench.write_table(catalog, ident, data, layout, target_size(data), tpch)
        return cache[key]

    return _write
