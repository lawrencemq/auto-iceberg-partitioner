"""DuckDB-backed benchmark harness (``pip install auto-iceberg-partitioner[bench]``).

Used by the test-suite and ``experiments/`` to confirm or deny the approach on real data:

* generate TPC-H data with DuckDB's ``tpch`` extension;
* physically write a table in any candidate :class:`Layout` (pyiceberg + DuckDB ORDER BY);
* measure ground-truth pruning with pyiceberg's own scan planner, an implementation
  independent of this library's replay code;
* compute exact selectivities with DuckDB.
"""

from __future__ import annotations

import datetime as dt
import gzip
import os
import random
import re
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
from pyiceberg import types as T
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.table.sorting import SortField, SortOrder
from pyiceberg.transforms import (
    BucketTransform,
    DayTransform,
    HourTransform,
    IdentityTransform,
    MonthTransform,
    TruncateTransform,
    YearTransform,
)

from . import values as V
from .model import Layout, Predicate, parse_transform
from .predicates import scan_expression
from .simulate import layout_order
from .workload import Workload, column_types

# --------------------------------------------------------------------------- DuckDB / TPC-H


def load_tpch_extension(con: Any) -> None:
    """Load DuckDB's tpch extension, downloading it through the HTTPS proxy if needed."""
    for stmt in ("LOAD tpch", "INSTALL tpch"):
        try:
            if stmt.startswith("INSTALL"):
                con.execute(stmt)
                con.execute("LOAD tpch")
            else:
                con.execute(stmt)
            return
        except Exception:  # noqa: BLE001 - fall through to the manual download
            pass
    import duckdb

    try:
        platform = con.execute("PRAGMA platform").fetchone()[0]
    except Exception:  # noqa: BLE001
        platform = "linux_amd64"
    url = f"https://extensions.duckdb.org/v{duckdb.__version__}/{platform}/tpch.duckdb_extension.gz"
    tmp = tempfile.mkdtemp(prefix="aip-duckdb-ext-")
    gz_path = os.path.join(tmp, "tpch.duckdb_extension.gz")
    path = os.path.join(tmp, "tpch.duckdb_extension")
    urllib.request.urlretrieve(url, gz_path)  # honours HTTPS_PROXY, unlike DuckDB's downloader
    with gzip.open(gz_path, "rb") as src, open(path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    con.execute(f"INSTALL '{path}'")
    con.execute("LOAD tpch")


def tpch_connection(sf: float):
    import duckdb

    con = duckdb.connect()
    load_tpch_extension(con)
    con.execute(f"CALL dbgen(sf={sf})")
    return con


def tpch_queries(con: Any) -> dict[int, str]:
    cur = con.cursor()
    try:
        return {int(n): q for n, q in cur.execute("SELECT query_nr, query FROM tpch_queries()").fetchall()}
    finally:
        cur.close()


_DATE_LIT = re.compile(r"CAST\('(\d{4}-\d{2}-\d{2})' AS date\)")


def tpch_workload(con: Any, variants: int = 5, seed: int = 0, max_shift_months: int = 12) -> list[str]:
    """TPC-H queries plus variants with all date literals shifted together (like qgen)."""
    rng = random.Random(seed)
    out: list[str] = []
    for _, q in sorted(tpch_queries(con).items()):
        for v in range(variants):
            shift = 0 if v == 0 else rng.randint(-max_shift_months, max_shift_months) * 30

            def sub(m: re.Match, shift: int = shift) -> str:
                d = dt.date.fromisoformat(m.group(1)) + dt.timedelta(days=shift)
                return f"CAST('{d.isoformat()}' AS date)"

            out.append(_DATE_LIT.sub(sub, q))
    return out


def fetch_arrow(con: Any, sql: str) -> pa.Table:
    """Run ``sql`` on its own cursor and return an Arrow table."""
    cur = con.cursor()
    try:
        return _fetch(cur.execute(sql))
    finally:
        cur.close()


def _fetch(res: Any) -> pa.Table:
    for name in ("to_arrow_table", "fetch_arrow_table", "arrow"):
        fn = getattr(res, name, None)
        if fn is not None:
            out = fn()
            return out.read_all() if hasattr(out, "read_all") else out
    raise RuntimeError("cannot fetch arrow from duckdb")


# --------------------------------------------------------------------------- Iceberg materialization


def sql_catalog(path: str, name: str = "bench", namespace: str = "bench"):
    from pyiceberg.catalog.sql import SqlCatalog

    os.makedirs(path, exist_ok=True)
    cat = SqlCatalog(name, uri=f"sqlite:///{path}/catalog.db", warehouse=f"file://{os.path.abspath(path)}")
    try:
        cat.create_namespace(namespace)
    except Exception:  # noqa: BLE001 - already exists
        pass
    return cat


def _iceberg_transform(s: str):
    name, param = parse_transform(s)
    return {
        "identity": lambda: IdentityTransform(),
        "year": lambda: YearTransform(),
        "month": lambda: MonthTransform(),
        "day": lambda: DayTransform(),
        "hour": lambda: HourTransform(),
        "bucket": lambda: BucketTransform(param),
        "truncate": lambda: TruncateTransform(param),
    }[name]()


def _iceberg_schema(data: pa.Table):
    from pyiceberg.catalog import Catalog

    return Catalog._convert_schema_if_needed(data.schema)


def order_for_layout(data: pa.Table, layout: Layout | None, con: Any | None = None) -> pa.Table:
    """Order rows as a writer for ``layout`` would. Linear sorts go through DuckDB ORDER BY
    (independent of this library); z-order uses the library's z-order key."""
    if layout is None or layout.sort is None:
        return data
    s = layout.sort
    if s.strategy == "linear" or len(s.columns) == 1:
        if con is None:
            import duckdb

            con = duckdb.connect()
        cur = con.cursor()
        try:
            cur.register("_aip_src", data)
            cols = ", ".join(f'"{c}" NULLS LAST' for c in s.columns)
            out = _fetch(cur.execute(f"SELECT * FROM _aip_src ORDER BY {cols}"))
        finally:
            cur.close()
        return out.cast(data.schema)
    types = column_types(_iceberg_schema(data))
    cols = {c: V.encode_array(data.column(c), types[c]) for c in s.columns}
    order = layout_order(Layout((), s), cols, types)[0]
    return data.take(pa.array(order))


def write_table(
    catalog: Any,
    identifier: str,
    data: pa.Table,
    layout: Layout | None = None,
    target_file_size_bytes: int | None = None,
    con: Any | None = None,
):
    """(Re)create ``identifier`` holding ``data`` physically laid out as ``layout``."""
    if catalog.table_exists(identifier):
        catalog.drop_table(identifier)
    # Learn the field ids the catalog assigns, so the spec can be created with the table
    # (an update_spec() afterwards would count as a layout change in the metadata).
    schema = catalog.create_table(identifier, schema=data.schema).schema()
    catalog.drop_table(identifier)
    spec = PartitionSpec()
    sort = SortOrder()
    if layout is not None and layout.partition:
        fields = []
        for i, pf in enumerate(layout.partition):
            src = schema.find_field(pf.column)
            name, _ = parse_transform(pf.transform)
            fields.append(PartitionField(src.field_id, 1000 + i, _iceberg_transform(pf.transform),
                                         f"{pf.column}_{name}"))
        spec = PartitionSpec(*fields)
    if layout is not None and layout.sort is not None and (
        layout.sort.strategy == "linear" or len(layout.sort.columns) == 1
    ):
        sort = SortOrder(*[SortField(source_id=schema.find_field(c).field_id, transform=IdentityTransform())
                           for c in layout.sort.columns])
    props = {}
    if target_file_size_bytes:
        props["write.target-file-size-bytes"] = str(int(target_file_size_bytes))
    table = catalog.create_table(identifier, schema=schema, partition_spec=spec, sort_order=sort,
                                 properties=props)
    table.append(order_for_layout(data, layout, con).cast(table.schema().as_arrow()))
    return catalog.load_table(identifier)


# --------------------------------------------------------------------------- ground truth


@dataclass
class GroundTruth:
    bytes_fraction: np.ndarray
    files_read: np.ndarray
    total_files: int


def measure_pruning(table: Any, workload: Workload) -> GroundTruth:
    """Per-scan bytes read fraction according to pyiceberg's planner (manifest + file stats)."""
    types = column_types(table.schema())
    all_tasks = list(table.scan().plan_files())
    total = float(sum(t.file.file_size_in_bytes for t in all_tasks))
    bf, fr = [], []
    for scan in workload.scans:
        expr = scan_expression(scan.predicates, types)
        tasks = list(table.scan(row_filter=expr).plan_files())
        bf.append(sum(t.file.file_size_in_bytes for t in tasks) / total if total else 1.0)
        fr.append(len(tasks))
    return GroundTruth(np.array(bf), np.array(fr, dtype=np.float64), len(all_tasks))


def _sql_literal(v: float | str, t: T.IcebergType) -> str:
    lit = V.to_iceberg_literal(v, t)
    if isinstance(t, T.DateType):
        return f"DATE '{lit}'"
    if V.is_timestamp(t):
        return f"TIMESTAMP '{lit.replace('+00:00', '')}'"
    if isinstance(lit, str):
        return "'" + lit.replace("'", "''") + "'"
    return str(lit)


def duckdb_condition(predicates: Sequence[Predicate], types: dict[str, T.IcebergType]) -> str:
    parts = []
    for p in predicates:
        c, t = f'"{p.column}"', types[p.column]
        lits = [_sql_literal(v, t) for v in p.values]
        parts.append({
            "eq": lambda: f"{c} = {lits[0]}",
            "lt": lambda: f"{c} < {lits[0]}",
            "le": lambda: f"{c} <= {lits[0]}",
            "gt": lambda: f"{c} > {lits[0]}",
            "ge": lambda: f"{c} >= {lits[0]}",
            "between": lambda: f"{c} BETWEEN {lits[0]} AND {lits[1]}",
            "in": lambda: f"{c} IN ({', '.join(lits)})",
            "is_null": lambda: f"{c} IS NULL",
            "not_null": lambda: f"{c} IS NOT NULL",
            "starts_with": lambda: f"starts_with({c}, {lits[0]})",
        }[p.op]())
    return " AND ".join(parts) or "TRUE"


def exact_selectivity(con: Any, relation: str, predicates: Sequence[Predicate],
                      types: dict[str, T.IcebergType]) -> float:
    cur = con.cursor()
    try:
        ((total, hit),) = cur.execute(
            f"SELECT count(*), count(*) FILTER (WHERE {duckdb_condition(predicates, types)}) FROM {relation}"
        ).fetchall()
    finally:
        cur.close()
    return hit / total if total else 0.0


def r_squared(observed: np.ndarray, predicted: np.ndarray) -> float:
    """R^2 against the identity line, as in the paper's Figure 9."""
    observed = np.asarray(observed, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    ss_res = float(((observed - predicted) ** 2).sum())
    ss_tot = float(((observed - observed.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else (1.0 if ss_res == 0 else 0.0)
