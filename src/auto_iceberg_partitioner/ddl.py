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


def spark_sql(table: str, current: Layout, target: Layout, rewrite: bool) -> list[str]:
    out: list[str] = []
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
            f"CALL system.rewrite_data_files(table => '{table}', strategy => 'sort', "
            f"sort_order => 'zorder({cols})'"
            + (", options => map('rewrite-all', 'true'));" if rewrite else ");")
        )
        return out
    elif current.sort != s:
        out.append(f"ALTER TABLE {table} WRITE ORDERED BY {', '.join(s.columns)};")
    if rewrite:
        strategy = "sort" if s is not None else "binpack"
        out.append(
            f"CALL system.rewrite_data_files(table => '{table}', strategy => '{strategy}', "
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
