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
import urllib.parse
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


def column_at(data: pa.Table, path: str) -> pa.ChunkedArray:
    """A column by lower-case dotted path, reaching into struct children."""
    import pyarrow.compute as pc

    parts = path.split(".")
    top = next(n for n in data.column_names if n.lower() == parts[0])
    col = data.column(top)
    for part in parts[1:]:
        names = [col.type.field(i).name for i in range(col.type.num_fields)]
        col = pc.struct_field(col, [next(i for i, n in enumerate(names) if n.lower() == part)])
    return col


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
            # DuckDB computes the order only; rows are taken from the original Arrow data so
            # types DuckDB would convert on the way back (e.g. arrow.uuid) are preserved.
            keys = pa.table({f"k{i}": column_at(data, c) for i, c in enumerate(s.columns)})
            keys = keys.append_column("_aip_row", pa.array(np.arange(data.num_rows, dtype=np.int64)))
            cur.register("_aip_src", keys)
            cols = ", ".join(f'"k{i}" NULLS LAST' for i in range(len(s.columns)))
            order = _fetch(cur.execute(f"SELECT _aip_row FROM _aip_src ORDER BY {cols}, _aip_row"))
        finally:
            cur.close()
        return data.take(order.column(0))
    types = column_types(_iceberg_schema(data))
    cols = {c: V.encode_array(column_at(data, c), types[c]) for c in s.columns}
    order = layout_order(Layout((), s), cols, types)[0]
    return data.take(pa.array(order))


def write_table(
    catalog: Any,
    identifier: str,
    data: pa.Table | Sequence[pa.Table],
    layout: Layout | None = None,
    target_file_size_bytes: int | None = None,
    con: Any | None = None,
    rows_per_file: float | None = None,
    rows_per_row_group: int | None = None,
):
    """(Re)create ``identifier`` holding ``data`` physically laid out as ``layout``.

    ``data`` may be a list of tables: each becomes its own append (snapshot), ordered by the
    layout within the batch only, as an ingestion job would write it. ``rows_per_file`` sets
    the writer's target size so files hold about that many rows (pyiceberg sizes files by
    in-memory Arrow bytes, not on-disk bytes).
    """
    batches = [data] if isinstance(data, pa.Table) else list(data)
    data = batches[0]
    if rows_per_file:
        total_rows = sum(b.num_rows for b in batches)
        arrow_bytes = sum(b.nbytes for b in batches)
        target_file_size_bytes = max(1, int(rows_per_file * arrow_bytes / max(total_rows, 1)))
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
                                         f"{pf.column.replace('.', '_')}_{name}"))
        spec = PartitionSpec(*fields)
    if layout is not None and layout.sort is not None and (
        layout.sort.strategy == "linear" or len(layout.sort.columns) == 1
    ):
        sort = SortOrder(*[SortField(source_id=schema.find_field(c).field_id, transform=IdentityTransform())
                           for c in layout.sort.columns])
    props = {}
    if target_file_size_bytes:
        props["write.target-file-size-bytes"] = str(int(target_file_size_bytes))
    if rows_per_row_group:
        props["write.parquet.row-group-limit"] = str(int(rows_per_row_group))
    table = catalog.create_table(identifier, schema=schema, partition_spec=spec, sort_order=sort,
                                 properties=props)
    arrow_schema = table.schema().as_arrow()
    for batch in batches:
        if batch.num_rows:
            table.append(order_for_layout(batch, layout, con).cast(arrow_schema))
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


def measure_row_groups(table: Any, workload: Workload) -> GroundTruth:
    """Per-scan bytes read fraction with row-group skipping, independent of this library's
    model: files come from pyiceberg's planner, and the row groups read from each are those
    pyarrow's own Parquet statistics filter keeps (``ParquetFileFragment.split_by_row_group``).
    A row group's bytes are its compressed column chunks, scaled to the file's size."""
    import pyarrow.dataset as ds
    import pyarrow.fs as pafs
    import pyarrow.parquet as pq

    types = column_types(table.schema())
    all_tasks = list(table.scan().plan_files())
    total = float(sum(t.file.file_size_in_bytes for t in all_tasks))
    fmt = ds.ParquetFileFormat()
    frags: dict[str, tuple[Any, np.ndarray]] = {}

    def fragment(task):
        path = task.file.file_path
        if path not in frags:
            local = urllib.parse.urlparse(path).path if path.startswith("file:") else path
            frag = fmt.make_fragment(local, filesystem=pafs.LocalFileSystem())
            md = pq.ParquetFile(local).metadata
            sizes = np.array([sum(md.row_group(r).column(j).total_compressed_size
                                  for j in range(md.num_columns)) for r in range(md.num_row_groups)], float)
            frags[path] = (frag, sizes * task.file.file_size_in_bytes / max(sizes.sum(), 1.0))
        return frags[path]

    bf, fr = [], []
    for scan in workload.scans:
        tasks = list(table.scan(row_filter=scan_expression(scan.predicates, types)).plan_files())
        read = 0.0
        for task in tasks:
            frag, sizes = fragment(task)
            expr = arrow_expression(scan.predicates, types, frag.physical_schema)
            if expr is None:
                read += float(sizes.sum())
                continue
            kept = [rg.id for piece in frag.split_by_row_group(filter=expr) for rg in piece.row_groups]
            read += float(sizes[kept].sum())
        bf.append(read / total if total else 1.0)
        fr.append(len(tasks))
    return GroundTruth(np.array(bf), np.array(fr, dtype=np.float64), len(all_tasks))


def arrow_expression(predicates: Sequence[Predicate], types: dict[str, T.IcebergType], schema: pa.Schema):
    """The conjunction of ``predicates`` as a pyarrow dataset expression over ``schema``."""
    import pyarrow.dataset as ds

    def resolve(path: str):
        names, typ = [], None
        fields = list(schema)
        for part in path.split("."):
            f = next((x for x in fields if x.name.lower() == part), None)
            if f is None:
                return None, None
            names.append(f.name)
            typ = f.type
            fields = list(typ) if pa.types.is_struct(typ) else []
        return ds.field(*names), typ

    def lit(v, t, typ):
        x = V.to_iceberg_literal(v, t)
        if isinstance(t, T.DateType):
            x = dt.date.fromisoformat(x)
        elif V.is_timestamp(t):
            x = dt.datetime.fromisoformat(x)
        return pa.scalar(x, type=typ)

    out = None
    for p in predicates:
        f, typ = resolve(p.column)
        if f is None:
            continue
        t = types[p.column]
        if p.op == "is_null":
            e = f.is_null()
        elif p.op == "not_null":
            e = f.is_valid()
        elif p.op == "starts_with":
            e = (f >= pa.scalar(p.values[0], typ)) & (f <= pa.scalar(p.values[0] + "\U0010ffff", typ))
        elif p.op == "in":
            e = f.isin(pa.array([lit(v, t, typ).as_py() for v in p.values], typ))
        elif p.op == "between":
            e = (f >= lit(p.values[0], t, typ)) & (f <= lit(p.values[1], t, typ))
        else:
            v = lit(p.values[0], t, typ)
            e = {"eq": f == v, "lt": f < v, "le": f <= v, "gt": f > v, "ge": f >= v}[p.op]
        out = e if out is None else out & e
    return out


def _sql_literal(v: float | str, t: T.IcebergType) -> str:
    lit = V.to_iceberg_literal(v, t)
    if isinstance(t, T.DateType):
        return f"DATE '{lit}'"
    if isinstance(t, T.TimestamptzType):
        return f"TIMESTAMPTZ '{lit}'"
    if V.is_timestamp(t):
        return f"TIMESTAMP '{lit}'"
    if isinstance(t, T.TimeType):
        micros = int(v)
        h, rem = divmod(micros, 3_600_000_000)
        m, rem = divmod(rem, 60_000_000)
        sec, us = divmod(rem, 1_000_000)
        return f"TIME '{h:02d}:{m:02d}:{sec:02d}.{us:06d}'"
    if isinstance(t, T.BooleanType):
        return "TRUE" if lit else "FALSE"
    if isinstance(t, T.UUIDType):
        return f"UUID '{lit}'"
    if isinstance(t, T.FloatType):
        return f"CAST({lit!r} AS REAL)"
    if isinstance(t, T.DecimalType):
        return f"CAST('{lit}' AS DECIMAL({t.precision}, {t.scale}))"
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
