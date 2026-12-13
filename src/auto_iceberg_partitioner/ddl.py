"""Render a recommended layout change as engine DDL."""

from __future__ import annotations

from .model import Layout, PartitionFieldSpec, parse_transform


def _spark_field(pf: PartitionFieldSpec) -> str:
    name, param = parse_transform(pf.transform)
    if name == "identity":
        return pf.column
    if name in ("year", "month", "day", "hour"):
        return f"{name}s({pf.column})"
    return f"{name}({param}, {pf.column})"


def _trino_field(pf: PartitionFieldSpec) -> str:
    name, param = parse_transform(pf.transform)
    if name == "identity":
        return pf.column
    if param is not None:
        return f"{name}({pf.column}, {param})"
    return f"{name}({pf.column})"


def _spark_call(table: str) -> tuple[str, str]:
    """``CALL`` prefix and table argument: procedures live in the table's catalog, so a
    ``catalog.db.table`` name calls ``catalog.system.*`` with ``table => 'db.table'``."""
    parts = table.split(".")
    if len(parts) >= 3:
        return f"{parts[0]}.system", ".".join(parts[1:])
    return "system", table


def spark_sql(table: str, current: Layout, target: Layout, rewrite: bool) -> list[str]:
    out: list[str] = []
    proc, arg = _spark_call(table)
    cur = {str(p): p for p in current.partition}
    new = {str(p): p for p in target.partition}
    for key, pf in cur.items():
        if key not in new:
            out.append(f"ALTER TABLE {table} DROP PARTITION FIELD {_spark_field(pf)};")
    for key, pf in new.items():
        if key not in cur:
            out.append(f"ALTER TABLE {table} ADD PARTITION FIELD {_spark_field(pf)};")
    s = target.sort
    if s is None:
        if current.sort is not None:
            out.append(f"ALTER TABLE {table} WRITE UNORDERED;")
    elif s.strategy == "zorder" and len(s.columns) > 1:
        out.append(
            f"-- Iceberg table metadata cannot record z-order; new writes stay unordered "
            f"until compaction. Cluster with:"
        )
        cols = ", ".join(s.columns)
        out.append(
            f"CALL {proc}.rewrite_data_files(table => '{arg}', strategy => 'sort', "
            f"sort_order => 'zorder({cols})'"
            + (", options => map('rewrite-all', 'true'));" if rewrite else ");")
        )
        return out
    elif current.sort != s:
        out.append(f"ALTER TABLE {table} WRITE ORDERED BY {', '.join(s.columns)};")
    if rewrite:
        strategy = "sort" if s is not None else "binpack"
        out.append(
            f"CALL {proc}.rewrite_data_files(table => '{arg}', strategy => '{strategy}', "
            f"options => map('rewrite-all', 'true'));"
        )
    return out


def trino_sql(table: str, current: Layout, target: Layout, rewrite: bool) -> list[str]:
    out: list[str] = []
    props = []
    if [str(p) for p in current.partition] != [str(p) for p in target.partition]:
        fields = ", ".join(f"'{_trino_field(p)}'" for p in target.partition)
        props.append(f"partitioning = ARRAY[{fields}]")
    s = target.sort
    if s is not None and s.strategy == "zorder" and len(s.columns) > 1:
        out.append("-- Trino cannot write z-order; use Spark rewrite_data_files with sort_order => 'zorder(...)'.")
    elif s != current.sort:
        cols = ", ".join(f"'{c}'" for c in (s.columns if s else ()))
        props.append(f"sorted_by = ARRAY[{cols}]")
    if props:
        out.append(f"ALTER TABLE {table} SET PROPERTIES {', '.join(props)};")
    if rewrite:
        out.append(f"ALTER TABLE {table} EXECUTE optimize;")
    return out


def statements(sql: list[str]) -> list[str]:
    """Executable statements from rendered DDL: comment lines dropped, ``;`` stripped."""
    out = []
    for stmt in sql:
        body = "\n".join(line for line in stmt.splitlines() if not line.strip().startswith("--")).strip()
        body = body.rstrip(";").strip()
        if body:
            out.append(body)
    return out
