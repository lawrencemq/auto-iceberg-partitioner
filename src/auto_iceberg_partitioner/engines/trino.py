"""Trino engine (secondary): a client for an existing Trino server with an Iceberg catalog.

Nothing is started locally. Point it at a server (``uri``, or ``AIP_TRINO_URI`` such as
``http://localhost:8080``) whose ``catalog`` is an Iceberg connector. The advisor reads
tables through pyiceberg, so pass ``load_table``: a callable that returns the pyiceberg
``Table`` for a table name, e.g. ``lambda n: rest_catalog.load_table(f"db.{n}")`` for the
catalog Trino uses.

Trino exposes no per-scan data file counts to a client, so :meth:`TrinoEngine.scan_metrics`
compares physical input bytes: the query's against a scan of the same table columns with no
filter. The ratio includes Trino's dynamic filtering, which prunes splits on partition values
and file statistics (``dynamic_filter_scope = "stats"``). File counts are estimated from it.

Requires ``pip install 'auto-iceberg-partitioner[trino]'``. Not exercised in this
repository's CI: the tests skip unless ``AIP_TRINO_URI`` is set.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Iterable, Sequence
from urllib.parse import urlparse

import pyarrow as pa

from .. import ddl
from ..model import Layout
from ..workload import Workload
from .base import Engine, ScanMetrics


def trino_partition_property(layout: Layout | None) -> str:
    if layout is None or not layout.partition:
        return ""
    return "partitioning = ARRAY[" + ", ".join(f"'{ddl._trino_field(p)}'" for p in layout.partition) + "]"


class TrinoEngine(Engine):
    name = "trino"
    dialect = "trino"
    dynamic_filter_scope = "stats"

    def __init__(
        self,
        load_table: Callable[[str], Any],
        *,
        uri: str | None = None,
        catalog: str = "iceberg",
        schema: str = "bench",
        user: str = "aip",
        connection: Any | None = None,
    ):
        self._load = load_table
        self.catalog = catalog
        self.schema = schema
        if connection is None:
            import trino

            uri = uri or os.environ.get("AIP_TRINO_URI")
            if not uri:
                raise ValueError("TrinoEngine needs uri= or AIP_TRINO_URI")
            u = urlparse(uri)
            connection = trino.dbapi.connect(host=u.hostname, port=u.port or 8080, user=user,
                                             http_scheme=u.scheme or "http",
                                             catalog=catalog, schema=schema)
        self.conn = connection

    def qualified(self, name: str) -> str:
        return f"{self.catalog}.{self.schema}.{name}"

    def _run(self, sql: str) -> tuple[list, dict]:
        cur = self.conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        return rows, dict(getattr(cur, "stats", None) or {})

    def write_table(
        self,
        name: str,
        data: pa.Table | Sequence[pa.Table],
        layout: Layout | None = None,
        *,
        target_file_bytes: int | None = None,
        compact: bool = True,
    ):
        """Write through pyiceberg is not possible here (the catalog is Trino's), so rows are
        inserted with ``INSERT ... VALUES``: only suitable for small test tables."""
        batches = [data] if isinstance(data, pa.Table) else list(data)
        full = self.qualified(name)
        props = [p for p in (trino_partition_property(layout),) if p]
        if layout is not None and layout.sort is not None and not layout.is_zorder:
            props.append("sorted_by = ARRAY[" + ", ".join(f"'{c}'" for c in layout.sort.columns) + "]")
        self._run(f"DROP TABLE IF EXISTS {full}")
        cols = ", ".join(f'"{f.name}" {_trino_type(f.type)}' for f in batches[0].schema)
        with_ = f" WITH ({', '.join(props)})" if props else ""
        self._run(f"CREATE TABLE {full} ({cols}){with_}")
        for batch in batches:
            for chunk in batch.to_batches(max_chunksize=1000):
                rows = pa.Table.from_batches([chunk]).to_pylist()
                if rows:
                    values = ", ".join("(" + ", ".join(_literal(v) for v in r.values()) + ")" for r in rows)
                    self._run(f"INSERT INTO {full} VALUES {values}")
        if target_file_bytes:
            self._run(f"ALTER TABLE {full} EXECUTE optimize(file_size_threshold => '{int(target_file_bytes)}B')")
        elif compact:
            self._run(f"ALTER TABLE {full} EXECUTE optimize")
        return self.load_table(name)

    def load_table(self, name: str):
        return self._load(name)

    def register(self, name: str, data: pa.Table) -> None:
        self.write_table(name, data, None, compact=False)

    def execute(self, statements: Iterable[str]) -> None:
        for stmt in ddl.statements(list(statements)):
            self._run(stmt)

    def scan_metrics(self, sql: str, table: str) -> ScanMetrics:
        t = self.load_table(table)
        wl = Workload.from_sql([sql], table, t.schema(), self.dialect)
        if not len(wl):
            raise RuntimeError(f"no scan of {table} in: {sql}")
        _, stats = self._run(sql)
        cols = sorted(set().union(*(s.projected_columns for s in wl.scans))) or ["1"]
        probe = ", ".join(f"count({c})" for c in cols)
        _, full = self._run(f"SELECT {probe} FROM {self.qualified(table)}")
        got = float(stats.get("physicalInputBytes", 0))
        ref = float(full.get("physicalInputBytes", 0)) * len(wl)
        frac = min(1.0, got / ref) if ref else 1.0
        files = list(t.scan().plan_files())
        total = float(sum(f.file.file_size_in_bytes for f in files)) * len(wl)
        n = len(files) * len(wl)
        read = int(round(frac * n))
        return ScanMetrics(read, n - read, frac * total, total)

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:  # noqa: BLE001
            pass


def _trino_type(t: pa.DataType) -> str:
    if pa.types.is_boolean(t):
        return "boolean"
    if pa.types.is_int8(t) or pa.types.is_int16(t) or pa.types.is_int32(t):
        return "integer"
    if pa.types.is_integer(t):
        return "bigint"
    if pa.types.is_float32(t):
        return "real"
    if pa.types.is_floating(t):
        return "double"
    if pa.types.is_decimal(t):
        return f"decimal({t.precision}, {t.scale})"
    if pa.types.is_date(t):
        return "date"
    if pa.types.is_timestamp(t):
        return "timestamp(6) with time zone" if t.tz else "timestamp(6)"
    if pa.types.is_time(t):
        return "time(6)"
    if getattr(t, "extension_name", None) == "arrow.uuid":
        return "uuid"
    if pa.types.is_binary(t) or pa.types.is_large_binary(t):
        return "varbinary"
    return "varchar"


def _literal(v: Any) -> str:
    import datetime as dt
    import uuid

    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, dt.datetime):
        return f"TIMESTAMP '{v.isoformat(sep=' ')}'"
    if isinstance(v, dt.date):
        return f"DATE '{v.isoformat()}'"
    if isinstance(v, dt.time):
        return f"TIME '{v.isoformat()}'"
    if isinstance(v, uuid.UUID):
        return f"UUID '{v}'"
    if isinstance(v, bytes):
        if len(v) == 16:
            return f"UUID '{uuid.UUID(bytes=v)}'"
        return f"X'{v.hex()}'"
    return "'" + str(v).replace("'", "''") + "'"
