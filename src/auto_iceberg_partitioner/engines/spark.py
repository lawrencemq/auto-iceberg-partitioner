"""PySpark + Iceberg engine (the primary engine).

A local ``SparkSession`` with the Iceberg Spark runtime and a Hadoop (file-system) catalog.
Tables are written by Spark's own Iceberg writer, so file sizes, the write distribution mode
and compaction (``rewrite_data_files``) behave as in production. The advisor reads the same
tables through pyiceberg (``StaticTable`` on the latest metadata file).

Pruning per query is counted from the files each Iceberg scan reads after Spark's runtime
(dynamic partition pruning) filters from joins and IN subqueries::

    with SparkEngine("/tmp/wh") as spark:
        t = spark.write_table("lineitem", arrow_table)
        rec = Advisor(t, queries, table_name="lineitem", dialect="spark").recommend()
        spark.execute(rec.to_sql("spark", spark.qualified("lineitem")))
        spark.scan_metrics("SELECT ... FROM lineitem WHERE ...", "lineitem")

Requires ``pyspark`` (``pip install 'auto-iceberg-partitioner[spark]'``) and Java 17+. The
Iceberg runtime jar is fetched from Maven Central on first use (``spark.jars.packages``);
set ``AIP_SPARK_PACKAGES`` to override, e.g. for an offline mirror.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import tempfile
from typing import Any, Iterable, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .. import ddl
from ..model import Layout
from .base import Engine, ScanMetrics

ICEBERG_VERSION = os.environ.get("AIP_ICEBERG_VERSION", "1.12.0")
# pyspark major.minor -> Iceberg Spark runtime artifact
_RUNTIMES = {"3.4": "3.4_2.12", "3.5": "3.5_2.12", "4.0": "4.0_2.13", "4.1": "4.1_2.13"}


def iceberg_package(spark_version: str, iceberg_version: str = ICEBERG_VERSION) -> str:
    mm = ".".join(spark_version.split(".")[:2])
    if mm not in _RUNTIMES:
        raise RuntimeError(f"no Iceberg Spark runtime known for Spark {spark_version}; "
                           "set AIP_SPARK_PACKAGES")
    return f"org.apache.iceberg:iceberg-spark-runtime-{_RUNTIMES[mm]}:{iceberg_version}"


def spark_partition_clause(layout: Layout | None) -> str:
    if layout is None or not layout.partition:
        return ""
    return "PARTITIONED BY (" + ", ".join(ddl._spark_field(p) for p in layout.partition) + ")"


def to_spark_arrow(data: pa.Table) -> pa.Table:
    """Spark has no uuid or time type: uuid -> string, time -> microseconds (long)."""
    cols, names = [], []
    for name, col in zip(data.column_names, data.columns):
        t = col.type
        if getattr(t, "extension_name", None) == "arrow.uuid":
            import uuid as _uuid

            col = pa.chunked_array([pa.array([None if b is None else str(_uuid.UUID(bytes=b))
                                              for b in chunk.storage.to_pylist()], pa.string())
                                    for chunk in col.chunks], pa.string())
        elif pa.types.is_time(t):
            col = pc.cast(col.cast(pa.time64("us")), pa.int64())
        cols.append(col)
        names.append(name)
    return pa.table(cols, names=names)


class SparkEngine(Engine):
    name = "spark"
    dialect = "spark"
    dynamic_filter_scope = "partition"

    def __init__(
        self,
        warehouse: str,
        *,
        catalog: str = "bench",
        namespace: str = "db",
        master: str = "local[2]",
        conf: dict[str, str] | None = None,
        spark: Any | None = None,
    ):
        self.warehouse = os.path.abspath(warehouse)
        self.catalog = catalog
        self.namespace = namespace
        self._own = spark is None
        self.spark = spark if spark is not None else self._session(master, conf or {})
        self.spark.sql(f"CREATE NAMESPACE IF NOT EXISTS {catalog}.{namespace}")
        self.spark.sql(f"USE {catalog}.{namespace}")
        self._tmp = tempfile.mkdtemp(prefix="aip-spark-")

    # ------------------------------------------------------------------ session

    def _session(self, master: str, conf: dict[str, str]):
        import pyspark
        from pyspark.sql import SparkSession

        packages = os.environ.get("AIP_SPARK_PACKAGES") or iceberg_package(pyspark.__version__)
        c = self.catalog
        b = (
            SparkSession.builder.master(master)
            .appName("auto-iceberg-partitioner")
            .config("spark.jars.packages", packages)
            .config("spark.sql.extensions",
                    "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
            .config(f"spark.sql.catalog.{c}", "org.apache.iceberg.spark.SparkCatalog")
            .config(f"spark.sql.catalog.{c}.type", "hadoop")
            .config(f"spark.sql.catalog.{c}.warehouse", self.warehouse)
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "8")
            # Measure scans, not metadata answers: no count/min/max push-down to manifests.
            .config("spark.sql.iceberg.aggregate-push-down.enabled", "false")
            # A static plan, so scan metrics are read from one tree.
            .config("spark.sql.adaptive.enabled", "false")
        )
        for k, v in conf.items():
            b = b.config(k, v)
        spark = b.getOrCreate()
        spark.sparkContext.setLogLevel("ERROR")
        return spark

    def close(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)
        if self._own:
            self.spark.stop()

    # ------------------------------------------------------------------ tables

    def qualified(self, name: str) -> str:
        return name if name.count(".") >= 2 else f"{self.catalog}.{self.namespace}.{name}"

    def _view(self, name: str, data: pa.Table) -> str:
        path = os.path.join(self._tmp, f"{name}.parquet")
        pq.write_table(to_spark_arrow(data), path)
        view = f"_aip_src_{re.sub(r'[^A-Za-z0-9_]', '_', name)}"
        self.spark.read.parquet(path).createOrReplaceTempView(view)
        return view

    def register(self, name: str, data: pa.Table) -> None:
        self.spark.sql(f"DROP VIEW IF EXISTS {name}")
        view = self._view(name, data)
        self.spark.sql(f"CREATE OR REPLACE TEMPORARY VIEW {name} AS SELECT * FROM {view}")

    def write_table(
        self,
        name: str,
        data: pa.Table | Sequence[pa.Table],
        layout: Layout | None = None,
        *,
        target_file_bytes: int | None = None,
        compact: bool = True,
        distribution_mode: str = "hash",
        properties: dict[str, str] | None = None,
    ):
        """Create ``name`` with ``layout`` and append ``data``. ``properties`` are extra table
        properties, e.g. ``{"write.delete.mode": "merge-on-read"}``."""
        batches = [data] if isinstance(data, pa.Table) else list(data)
        full = self.qualified(name)
        props = {"format-version": "2", "write.distribution-mode": distribution_mode}
        if target_file_bytes:
            props["write.target-file-size-bytes"] = str(int(target_file_bytes))
        props.update(properties or {})
        tbl = ", ".join(f"'{k}'='{v}'" for k, v in props.items())
        first = self._view(f"{name}_0", batches[0])
        self.spark.sql(f"DROP TABLE IF EXISTS {full}")
        self.spark.sql(f"CREATE TABLE {full} USING iceberg {spark_partition_clause(layout)} "
                       f"TBLPROPERTIES ({tbl}) AS SELECT * FROM {first} LIMIT 0")
        sort = layout.sort if layout is not None else None
        if sort is not None and not layout.is_zorder:
            self.spark.sql(f"ALTER TABLE {full} WRITE ORDERED BY {', '.join(sort.columns)}")
        for i, batch in enumerate(batches):
            if batch.num_rows:
                view = first if i == 0 else self._view(f"{name}_{i}", batch)
                self.spark.sql(f"INSERT INTO {full} SELECT * FROM {view}")
        if compact or (layout is not None and layout.is_zorder):
            self.compact(name, layout)
        return self.load_table(name)

    def compact(self, name: str, layout: Layout | None = None) -> None:
        """Rewrite all files at the target size, in the layout's order (z-order via sort_order)."""
        full = self.qualified(name)
        proc, arg = ddl._spark_call(full)
        opts = "options => map('rewrite-all', 'true')"
        if layout is not None and layout.is_zorder:
            cols = ", ".join(layout.sort.columns)
            call = f"strategy => 'sort', sort_order => 'zorder({cols})', {opts}"
        elif layout is not None and layout.sort is not None:
            call = f"strategy => 'sort', {opts}"
        else:
            call = f"strategy => 'binpack', {opts}"
        self.spark.sql(f"CALL {proc}.rewrite_data_files(table => '{arg}', {call})")

    def run_query(self, sql: str, table: str) -> None:
        self.spark.sql(sql).collect()

    def full_scan(self, name: str) -> None:
        # the noop sink materializes every column without the cost of writing them anywhere
        self.spark.table(self.qualified(name)).write.format("noop").mode("overwrite").save()

    def copy_table(self, src: str, dst: str, *, num_files: int | None = None):
        s, d = self.qualified(src), self.qualified(dst)
        props = self.spark.sql(f"SHOW TBLPROPERTIES {s}").collect()
        keep = {r[0]: r[1] for r in props if r[0].startswith("write.") or r[0] == "format-version"}
        df = self.spark.table(s)
        df = df.repartition(num_files) if num_files else df
        self.spark.sql(f"DROP TABLE IF EXISTS {d}")
        w = df.writeTo(d).using("iceberg")
        for k, v in keep.items():
            w = w.tableProperty(k, v)
        w.create()
        return self.load_table(dst)

    def load_table(self, name: str):
        from pyiceberg.table import StaticTable

        parts = self.qualified(name).split(".")
        meta = os.path.join(self.warehouse, *parts[1:], "metadata")
        hint = os.path.join(meta, "version-hint.text")
        if os.path.exists(hint):
            version = open(hint).read().strip()
            path = os.path.join(meta, f"v{version}.metadata.json")
        else:
            path = max(glob.glob(os.path.join(meta, "v*.metadata.json")),
                       key=lambda p: int(re.search(r"v(\d+)\.metadata", p).group(1)))
        return StaticTable.from_metadata(path)

    def execute(self, statements: Iterable[str]) -> None:
        for stmt in ddl.statements(list(statements)):
            self.spark.sql(stmt)

    # ------------------------------------------------------------------ metrics

    def scan_metrics(self, sql: str, table: str) -> ScanMetrics:
        """Run ``sql`` and report the Iceberg files Spark actually scanned for ``table``.

        Files are counted from each ``BatchScan``'s *filtered* input partitions, i.e.
        after runtime filtering (dynamic partition pruning from joins and IN
        subqueries). Iceberg's ``resultDataFiles`` metric is fixed at planning time,
        before runtime filters apply, so it is only used as a fallback. A query that
        scans the table more than once reports the sum over its scans.
        """
        df = self.spark.sql(sql)
        df.collect()
        full = self.qualified(table)
        found: list[tuple[int, int]] = []

        def files_of(node) -> tuple[int, int] | None:
            try:
                parts = node.filteredPartitions()
            except Exception:  # noqa: BLE001 - older Spark or non-Iceberg scan
                return None
            sizes: dict[str, int] = {}
            for i in range(parts.size()):
                group = parts.apply(i)
                for j in range(group.size()):
                    tasks = group.apply(j).taskGroup().tasks().iterator()
                    while tasks.hasNext():
                        f = tasks.next().file()
                        sizes[str(f.location())] = int(f.fileSizeInBytes())
            return len(sizes), sum(sizes.values())

        def walk(node):
            if node.nodeName().startswith("BatchScan") and node.nodeName().endswith(full):
                got = files_of(node)
                if got is None:
                    m = node.metrics()
                    get = lambda k: int(m.apply(k).value()) if m.contains(k) else 0  # noqa: E731
                    got = (get("resultDataFiles"), get("totalDataFileSize"))
                found.append(got)
            for i in range(node.children().size()):
                walk(node.children().apply(i))
            subs = node.subqueries()
            for i in range(subs.size()):
                walk(subs.apply(i))

        walk(df._jdf.queryExecution().executedPlan())
        if not found:
            raise RuntimeError(f"no Iceberg scan of {full} in the plan of: {sql}")
        files = list(self.load_table(table).scan().plan_files())
        n_total = len(files) * len(found)
        total = float(sum(t.file.file_size_in_bytes for t in files)) * len(found)
        read = sum(f[0] for f in found)
        return ScanMetrics(read, n_total - read, float(sum(f[1] for f in found)), total)
