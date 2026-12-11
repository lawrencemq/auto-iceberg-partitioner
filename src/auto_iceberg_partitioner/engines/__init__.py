"""Execution engines for benchmarking and applying recommendations.

The advisor itself is engine-neutral: it reads Iceberg metadata (pyiceberg) and SQL text
(sqlglot). Engines are used to *check* it end to end. Each one writes tables in a layout
with that engine's own writer, executes the DDL the advisor renders for it, and measures
the pruning that engine actually achieves for a query.

* :class:`~auto_iceberg_partitioner.engines.spark.SparkEngine` (primary): local PySpark with
  the Iceberg Spark runtime. Pruning counts the files each Iceberg scan reads after Spark's
  runtime (dynamic partition pruning) filters. Those prune by partition values only, so the
  advisor models joins with ``dynamic_filter_scope="partition"`` for Spark.
* :class:`~auto_iceberg_partitioner.engines.duckdb.DuckDBEngine`: pyiceberg as the writer,
  DuckDB for SQL, pyiceberg's planner as the pruning oracle (the original harness).
* :class:`~auto_iceberg_partitioner.engines.trino.TrinoEngine`: a client for an existing
  Trino server with an Iceberg catalog (pruning from physical input bytes; unverified here).

Engines are optional dependencies: ``auto-iceberg-partitioner[spark]``, ``[bench]``
(DuckDB) and ``[trino]``.
"""

from __future__ import annotations

from .base import Engine, ScanMetrics

__all__ = ["Engine", "ScanMetrics", "SparkEngine", "DuckDBEngine", "TrinoEngine"]


def __getattr__(name: str):  # lazy: engines import heavy optional dependencies
    if name == "SparkEngine":
        from .spark import SparkEngine

        return SparkEngine
    if name == "DuckDBEngine":
        from .duckdb import DuckDBEngine

        return DuckDBEngine
    if name == "TrinoEngine":
        from .trino import TrinoEngine

        return TrinoEngine
    raise AttributeError(name)
