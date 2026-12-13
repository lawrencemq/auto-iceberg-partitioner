"""DuckDB engine (secondary): pyiceberg writes, DuckDB runs SQL, pyiceberg plans scans.

The library's original benchmark harness wrapped in the :class:`Engine` interface. Tables
are written by pyiceberg into a SQLite-backed catalog (:func:`bench.write_table`); queries
run in DuckDB over the table's Arrow data. Pruning comes from pyiceberg's planner, with
join filters turned into IN lists from the registered dimension tables, so file min/max
statistics as well as partition values prune them (``dynamic_filter_scope = "stats"``).

There is no Iceberg DDL to run here: :meth:`DuckDBEngine.apply` rewrites the table in the
recommended layout instead. Requires ``pip install 'auto-iceberg-partitioner[bench]'``.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import pyarrow as pa

from .. import bench
from ..joins import Dimension
from ..model import Layout
from ..workload import Workload
from .base import Engine, ScanMetrics


class DuckDBEngine(Engine):
    name = "duckdb"
    dialect = "duckdb"
    dynamic_filter_scope = "stats"

    def __init__(self, warehouse: str, *, namespace: str = "bench", con: Any | None = None):
        import duckdb

        self.warehouse = warehouse
        self.namespace = namespace
        self.catalog = bench.sql_catalog(warehouse, namespace=namespace)
        self.con = con if con is not None else duckdb.connect()
        self.dimensions: dict[str, Dimension] = {}

    def qualified(self, name: str) -> str:
        return f"{self.namespace}.{name}"

    def register(self, name: str, data: pa.Table) -> None:
        self.con.register(name, data)
        self.dimensions[name.lower()] = Dimension.from_arrow(name, data)

    def write_table(
        self,
        name: str,
        data: pa.Table | Sequence[pa.Table],
        layout: Layout | None = None,
        *,
        target_file_bytes: int | None = None,
        compact: bool = True,
        rows_per_file: float | None = None,
    ):
        """``compact`` is accepted for interface parity: pyiceberg has no compaction, and its
        writer already sorts each batch by the layout (see :func:`bench.write_table`)."""
        table = bench.write_table(self.catalog, self.qualified(name), data, layout,
                                  target_file_size_bytes=target_file_bytes, con=self.con,
                                  rows_per_file=rows_per_file)
        self.con.register(name, table.scan().to_arrow())
        return table

    def load_table(self, name: str):
        return self.catalog.load_table(self.qualified(name))

    def execute(self, statements: Iterable[str]) -> None:
        for stmt in statements:
            self.con.execute(stmt)

    def apply(self, name: str, layout: Layout, *, target_file_bytes: int | None = None):
        """Rewrite ``name`` in ``layout`` (the DuckDB stand-in for running the DDL)."""
        table = self.load_table(name)
        target = target_file_bytes or int(table.properties.get("write.target-file-size-bytes", 0)) or None
        return self.write_table(name, table.scan().to_arrow(), layout, target_file_bytes=target)

    def scan_metrics(self, sql: str, table: str) -> ScanMetrics:
        self.con.execute(sql).fetchall()
        t = self.load_table(table)
        wl = Workload.from_sql([sql], table, t.schema(), self.dialect,
                               dimensions=list(self.dimensions.values()) or None)
        if not len(wl):
            raise RuntimeError(f"no scan of {table} in: {sql}")
        files = list(t.scan().plan_files())
        total = float(sum(f.file.file_size_in_bytes for f in files))
        truth = bench.measure_pruning(t, wl)
        read = int(truth.files_read.sum())
        n = len(wl)
        return ScanMetrics(read, len(files) * n - read, float(truth.bytes_fraction.sum() * total), total * n)

    def close(self) -> None:
        self.con.close()
