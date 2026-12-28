"""Turn SQL query text into per-table scans (the paper's Stage 1 telemetry, from query text).

For every reference to the target table in a query we emit one :class:`Scan` holding the
conjunctive single-column predicates on that table (from WHERE and JOIN ... ON) and the
columns of the table the query reads. Predicates that cannot help data skipping
(column-to-column comparisons, non-literal subqueries, NOT/<>, ORs across columns) are
dropped, which is the conservative choice: they can only make a scan read *more*.
"""

from __future__ import annotations

import calendar
import datetime as dt
import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Iterator, Mapping, Sequence

import sqlglot
from pyiceberg import types as T
from pyiceberg.schema import Schema
from sqlglot import exp

from . import values as V
from .joins import Dimension, dynamic_predicate
from .model import Predicate, Scan

log = logging.getLogger(__name__)

ColumnTypes = Mapping[str, T.IcebergType]


class _NotConstant(Exception):
    pass


@dataclass(frozen=True)
class _Interval:
    amount: float
    unit: str


# --------------------------------------------------------------------------- constant folding


def _cast(v, to: exp.DataType | None):
    if to is None or not isinstance(to, exp.DataType):
        return v
    name = to.this.name
    if name in ("DATE", "DATE32"):
        if isinstance(v, dt.datetime):
            return v.date()
        if isinstance(v, dt.date):
            return v
        return dt.date.fromisoformat(str(v).strip()[:10])
    if name.startswith("TIMESTAMP") or name == "DATETIME":
        if isinstance(v, dt.datetime):
            return v
        if isinstance(v, dt.date):
            return dt.datetime.combine(v, dt.time())
        return V.parse_datetime(str(v))
    if name in ("INT", "BIGINT", "SMALLINT", "TINYINT", "INT128", "UBIGINT", "UINT"):
        return int(float(v))
    if name in ("DECIMAL", "DOUBLE", "FLOAT", "NUMERIC", "BIGDECIMAL"):
        return float(v)
    if name in ("VARCHAR", "TEXT", "CHAR", "NVARCHAR", "STRING", "NCHAR"):
        return str(v)
    return v


def _add_months(d: dt.date, months: int):
    y, m = divmod(d.month - 1 + months, 12)
    y += d.year
    m += 1
    day = min(d.day, calendar.monthrange(y, m)[1])
    return d.replace(year=y, month=m, day=day)


def _shift(value, iv: _Interval, sign: int):
    if not isinstance(value, dt.date):
        raise _NotConstant
    n = iv.amount * sign
    unit = iv.unit
    if unit in ("YEAR", "MONTH", "QUARTER"):
        months = int(n) * {"YEAR": 12, "MONTH": 1, "QUARTER": 3}[unit]
        return _add_months(value, months)
    delta = {
        "WEEK": dt.timedelta(weeks=n),
        "DAY": dt.timedelta(days=n),
        "HOUR": dt.timedelta(hours=n),
        "MINUTE": dt.timedelta(minutes=n),
        "SECOND": dt.timedelta(seconds=n),
    }.get(unit)
    if delta is None:
        raise _NotConstant
    if not isinstance(value, dt.datetime) and unit in ("HOUR", "MINUTE", "SECOND"):
        value = dt.datetime.combine(value, dt.time())
    return value + delta


def _const(node: exp.Expression):
    if isinstance(node, exp.Paren):
        return _const(node.this)
    if isinstance(node, exp.Literal):
        if node.is_string:
            return node.this
        try:
            return int(node.this)
        except ValueError:
            return float(node.this)
    if isinstance(node, exp.Boolean):
        return bool(node.this)
    if isinstance(node, exp.Neg):
        v = _const(node.this)
        if isinstance(v, (int, float)):
            return -v
        raise _NotConstant
    if isinstance(node, (exp.Cast, exp.TryCast)):
        return _cast(_const(node.this), node.args.get("to"))
    if isinstance(node, exp.Interval):
        amount = _const(node.this)
        unit = node.text("unit").upper()
        if isinstance(amount, str):
            parts = amount.split()
            amount = float(parts[0])
            if len(parts) > 1 and not unit:
                unit = parts[1].upper()
        unit = unit.rstrip("S") if unit.endswith("S") and unit != "S" else unit
        return _Interval(float(amount), unit)
    if isinstance(node, (exp.Add, exp.Sub)):
        sign = 1 if isinstance(node, exp.Add) else -1
        left, right = _const(node.left), _const(node.right)
        if isinstance(right, _Interval):
            return _shift(left, right, sign)
        if isinstance(left, _Interval) and sign == 1:
            return _shift(right, left, 1)
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return left + sign * right
        raise _NotConstant
    if isinstance(node, (exp.Mul, exp.Div)):
        left, right = _const(node.left), _const(node.right)
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return left * right if isinstance(node, exp.Mul) else left / right
        raise _NotConstant
    if isinstance(node, (exp.TsOrDsToDate, exp.Date)) and node.this is not None:
        return _cast(_const(node.this), exp.DataType.build("DATE"))
    raise _NotConstant


def _try_const(node):
    try:
        v = _const(node)
    except (_NotConstant, ValueError, TypeError, OverflowError):
        return None, False
    if isinstance(v, _Interval):
        return None, False
    return v, True


# --------------------------------------------------------------------------- predicate extraction

_CMP = {exp.EQ: "eq", exp.GT: "gt", exp.GTE: "ge", exp.LT: "lt", exp.LTE: "le"}
_FLIP = {"gt": "lt", "ge": "le", "lt": "gt", "le": "ge", "eq": "eq"}


class _ScanContext:
    def __init__(self, alias: str, columns: ColumnTypes | None, single_source: bool):
        self.alias = alias
        self.columns = columns
        self.single_source = single_source

    def owns(self, col: exp.Expression) -> str | None:
        parts = _parts(col)
        if not parts or parts[-1] in ("", "*"):
            return None
        if self.columns is not None and len(parts) > 1:
            # ``a.b.c`` may be alias ``a`` + struct path ``b.c``, or the path ``a.b.c`` itself.
            for k in range(len(parts)):
                path, prefix = ".".join(parts[k:]), parts[:k]
                if path in self.columns and (not prefix or prefix[-1] == self.alias):
                    return path
            return None
        name = parts[-1]
        if self.columns is not None and name not in self.columns:
            return None
        qual = parts[-2] if len(parts) > 1 else ""
        if qual:
            return name if qual == self.alias else None
        return name if (self.columns is not None or self.single_source) else None

    def struct_leaves(self, col: exp.Expression) -> list[str]:
        """Leaf columns under a struct reference (``SELECT payload``), for projection."""
        if self.columns is None:
            return []
        parts = _parts(col)
        for k in range(len(parts)):
            path, prefix = ".".join(parts[k:]), parts[:k]
            if prefix and prefix[-1] != self.alias:
                continue
            leaves = [c for c in self.columns if c.startswith(path + ".")]
            if leaves:
                return leaves
        return []


def _parts(node: exp.Expression) -> list[str]:
    """Identifier parts of a column reference, outermost first; struct access chains that
    sqlglot parses as ``Dot`` are flattened too."""
    if isinstance(node, exp.Column):
        return [p.name.lower() for p in node.parts]
    if isinstance(node, exp.Dot):
        left, right = _parts(node.this), node.expression
        if not left or not isinstance(right, (exp.Identifier, exp.Var)):
            return []
        return left + [right.name.lower()]
    return []


def _column_of(node: exp.Expression, ctx: _ScanContext) -> str | None:
    while isinstance(node, (exp.Paren, exp.Cast, exp.TryCast)):
        node = node.this
    if isinstance(node, (exp.Column, exp.Dot)):
        return ctx.owns(node)
    return None


def _like_predicate(column: str, pattern: str) -> Predicate | None:
    if "%" not in pattern and "_" not in pattern:
        return Predicate(column, "eq", (pattern,))
    prefix = pattern.split("%", 1)[0]
    if "_" in prefix or not prefix:
        return None
    return Predicate(column, "starts_with", (prefix,))


def _extract(cond: exp.Expression, ctx: _ScanContext) -> list[Predicate]:
    if isinstance(cond, exp.Paren):
        return _extract(cond.this, ctx)
    if isinstance(cond, exp.And):
        return _extract(cond.left, ctx) + _extract(cond.right, ctx)
    op = _CMP.get(type(cond))
    if op is not None:
        col = _column_of(cond.left, ctx)
        if col is not None:
            v, ok = _try_const(cond.right)
            return [Predicate(col, op, (v,))] if ok and v is not None else []
        col = _column_of(cond.right, ctx)
        if col is not None:
            v, ok = _try_const(cond.left)
            return [Predicate(col, _FLIP[op], (v,))] if ok and v is not None else []
        return []
    if isinstance(cond, exp.Between):
        col = _column_of(cond.this, ctx)
        lo, ok1 = _try_const(cond.args.get("low"))
        hi, ok2 = _try_const(cond.args.get("high"))
        if col and ok1 and ok2:
            return [Predicate(col, "between", (lo, hi))]
        return []
    if isinstance(cond, exp.In):
        if cond.args.get("query") is not None or cond.args.get("unnest") is not None:
            return []
        col = _column_of(cond.this, ctx)
        if col is None:
            return []
        vals = []
        for e in cond.expressions:
            v, ok = _try_const(e)
            if not ok or v is None:
                return []
            vals.append(v)
        return [Predicate(col, "in", tuple(vals))] if vals else []
    if isinstance(cond, exp.Is) and isinstance(cond.expression, exp.Null):
        col = _column_of(cond.this, ctx)
        return [Predicate(col, "is_null")] if col else []
    if isinstance(cond, exp.Not):
        inner = cond.this
        while isinstance(inner, exp.Paren):
            inner = inner.this
        if isinstance(inner, exp.Is) and isinstance(inner.expression, exp.Null):
            col = _column_of(inner.this, ctx)
            return [Predicate(col, "not_null")] if col else []
        return []
    if isinstance(cond, exp.Like):
        col = _column_of(cond.this, ctx)
        pat, ok = _try_const(cond.expression)
        if col and ok and isinstance(pat, str):
            p = _like_predicate(col, pat)
            return [p] if p else []
        return []
    if isinstance(cond, exp.Or):
        return _or_envelope([_extract(c, ctx) for c in cond.flatten()])
    return []


def _branch_constraint(preds: list[Predicate]):
    """Summarize one OR-branch's predicates on a column as a value set or a [lo, hi] range."""
    values = None
    lo = hi = None
    for p in preds:
        if p.op in ("eq", "in"):
            s = set(p.values)
            values = s if values is None else values & s
        elif p.op in ("ge", "gt"):
            lo = p.values[0] if lo is None else max(lo, p.values[0])
        elif p.op in ("le", "lt"):
            hi = p.values[0] if hi is None else min(hi, p.values[0])
        elif p.op == "between":
            lo = p.values[0] if lo is None else max(lo, p.values[0])
            hi = p.values[1] if hi is None else min(hi, p.values[1])
    if values is not None:
        return ("set", values)
    if lo is None and hi is None:
        return None
    return ("range", (lo, hi))


def _or_envelope(branches: list[list[Predicate]]) -> list[Predicate]:
    """Relax a disjunction to per-column envelopes over columns constrained in *every* branch.

    ``(a = 1 AND b < 5) OR (a = 2 AND b < 9)`` becomes ``a IN (1, 2) AND b <= 9``: any row
    matching the OR matches the envelope, so pruning with it is safe.
    """
    if not branches or any(not b for b in branches):
        return []
    common = set.intersection(*({p.column for p in b} for b in branches))
    out: list[Predicate] = []
    for col in sorted(common):
        cons = [_branch_constraint([p for p in b if p.column == col]) for b in branches]
        if any(c is None for c in cons):
            continue
        try:
            if all(kind == "set" for kind, _ in cons):
                vals: list = []
                for _, s in cons:
                    vals.extend(sorted(s))
                out.append(Predicate(col, "in", tuple(dict.fromkeys(vals))))
                continue
            los, his = [], []
            for kind, payload in cons:
                if kind == "set":
                    if not payload:
                        continue
                    los.append(min(payload))
                    his.append(max(payload))
                else:
                    los.append(payload[0])
                    his.append(payload[1])
            lo = None if any(v is None for v in los) else min(los)
            hi = None if any(v is None for v in his) else max(his)
        except TypeError:  # incomparable literal types
            continue
        if lo is not None and hi is not None:
            out.append(Predicate(col, "between", (lo, hi)))
        elif lo is not None:
            out.append(Predicate(col, "ge", (lo,)))
        elif hi is not None:
            out.append(Predicate(col, "le", (hi,)))
    return out


# --------------------------------------------------------------------------- scans


def _table_matches(tbl: exp.Table, target: Sequence[str]) -> bool:
    parts = [p.lower() for p in (tbl.catalog, tbl.db, tbl.name) if p]
    if not parts:
        return False
    k = min(len(parts), len(target))
    return parts[-k:] == list(target[-k:])


def _signature(tree: exp.Expression) -> str:
    def strip(node):
        if isinstance(node, exp.Literal):
            return exp.Placeholder()
        return node

    return tree.copy().transform(strip).sql()


def _conjuncts(node: exp.Expression) -> list[exp.Expression]:
    while isinstance(node, exp.Paren):
        node = node.this
    if isinstance(node, exp.And):
        return _conjuncts(node.left) + _conjuncts(node.right)
    return [node]


def _select_sources(select: exp.Select) -> dict[str, str]:
    """alias -> table name for the tables directly in a SELECT's FROM / JOINs."""
    out: dict[str, str] = {}
    frm = select.args.get("from_") or select.args.get("from")
    nodes = [frm.this] if frm is not None else []
    nodes += [j.this for j in select.args.get("joins") or []]
    for n in nodes:
        if isinstance(n, exp.Table):
            out[n.alias_or_name.lower()] = n.name.lower()
    return out


def _resolve_dimension(col: exp.Column, sources: dict[str, str], own_alias: str,
                       dimensions: Mapping[str, Dimension]):
    qual = col.table.lower()
    name = col.name.lower()
    if qual:
        table = sources.get(qual)
        dim = dimensions.get(table) if table else None
        return (qual, dim) if dim is not None and name in dim.types else None
    for alias, table in sources.items():
        dim = dimensions.get(table)
        if alias != own_alias and dim is not None and name in dim.types:
            return alias, dim
    return None


def _dimension_filters(dim: Dimension, alias: str, conds: list, single_source: bool) -> list[Predicate]:
    dctx = _ScanContext(alias, dim.types, single_source)
    preds: list[Predicate] = []
    for c in conds:
        preds.extend(_extract(c, dctx))
    return [q for p in preds if (q := _coerce(p, dim.types)) is not None]


def _dynamic_filters(select: exp.Select, ctx: _ScanContext, conds: list,
                     dimensions: Mapping[str, Dimension], max_in_list: int) -> list[Predicate]:
    sources = _select_sources(select)
    out: list[Predicate] = []
    for cond in conds:
        for node in _conjuncts(cond):
            if isinstance(node, exp.EQ) and isinstance(node.left, exp.Column) and isinstance(node.right, exp.Column):
                for mine, other in ((node.left, node.right), (node.right, node.left)):
                    col = ctx.owns(mine)
                    hit = _resolve_dimension(other, sources, ctx.alias, dimensions) if col else None
                    if hit is None:
                        continue
                    dalias, dim = hit
                    dpreds = _dimension_filters(dim, dalias, conds, single_source=False)
                    if dpreds:
                        keys = dim.matching_keys(dpreds, other.name)
                        out.append(dynamic_predicate(col, keys, max_in_list))
                    break
            elif isinstance(node, exp.In) and node.args.get("query") is not None:
                col = _column_of(node.this, ctx)
                sub = node.args["query"]
                sub = sub.this if isinstance(sub, exp.Subquery) else sub
                if col is None or not isinstance(sub, exp.Select) or len(sub.expressions) != 1:
                    continue
                key = sub.expressions[0]
                srcs = _select_sources(sub)
                if not isinstance(key, exp.Column) or len(srcs) != 1:
                    continue
                ((salias, sname),) = srcs.items()
                dim = dimensions.get(sname)
                if dim is None or key.name.lower() not in dim.types:
                    continue
                where = sub.args.get("where")
                dpreds = _dimension_filters(dim, salias, [where.this] if where is not None else [], True)
                if dpreds:
                    out.append(dynamic_predicate(col, dim.matching_keys(dpreds, key.name), max_in_list))
    return out


def _scans_from_tree(
    tree: exp.Expression,
    target: Sequence[str],
    columns: ColumnTypes | None,
    weight: float,
    source: str,
    dimensions: Mapping[str, Dimension] | None = None,
    max_in_list: int = 256,
) -> list[tuple[list[Predicate], set[str], str, list[Predicate]]]:
    sig = _signature(tree)
    out = []
    for tbl in tree.find_all(exp.Table):
        if not _table_matches(tbl, target):
            continue
        select = tbl.find_ancestor(exp.Select)
        if select is None:
            continue
        alias = tbl.alias_or_name.lower()
        joins = select.args.get("joins") or []
        ctx = _ScanContext(alias, columns, single_source=not joins)

        conds = []
        where = select.args.get("where")
        if where is not None:
            conds.append(where.this)
        for j in joins:
            on = j.args.get("on")
            if on is not None:
                conds.append(on)
        preds: list[Predicate] = []
        for c in conds:
            preds.extend(_extract(c, ctx))
        dynamic = _dynamic_filters(select, ctx, conds, dimensions, max_in_list) if dimensions else []

        projected: set[str] = set()
        star = any(
            isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star))
            for e in select.expressions
        )
        if star and columns is not None:
            projected = set(columns)
        for col in select.find_all(exp.Column, exp.Dot):
            if isinstance(col.parent, exp.Dot) and col is col.parent.this:
                continue  # the outer Dot is the whole reference
            if col.find_ancestor(exp.Select) is not select and col.table.lower() != alias:
                continue
            name = ctx.owns(col)
            if name:
                projected.add(name)
            else:
                projected.update(ctx.struct_leaves(col))
        projected.update(p.column for p in preds + dynamic)
        out.append((preds, projected, sig, dynamic))
    return out


def _coerce(pred: Predicate, columns: ColumnTypes) -> Predicate | None:
    t = columns.get(pred.column)
    if t is None or V.kind_of(t) == V.UNSUPPORTED:
        return None
    try:
        vals = tuple(V.encode_literal(v, t) for v in pred.values)
    except (TypeError, ValueError):
        return None
    if pred.op == "starts_with" and V.kind_of(t) != V.STRING:
        return None
    if pred.op == "between" and vals[0] is not None and vals[1] is not None and vals[0] > vals[1]:
        vals = (vals[1], vals[0])
    return Predicate(pred.column, pred.op, vals)


def column_types(schema: Schema | ColumnTypes) -> dict[str, T.IcebergType]:
    if isinstance(schema, Schema):
        return {name: f.field_type for name, f in V.leaf_fields(schema.fields)}
    return {k.lower(): v for k, v in schema.items()}


class Workload:
    """A weighted set of scans over one table."""

    def __init__(self, scans: Iterable[Scan], skipped: Sequence[str] = ()):
        self.scans: list[Scan] = list(scans)
        self.skipped: list[str] = list(skipped)

    def __len__(self) -> int:
        return len(self.scans)

    def __iter__(self) -> Iterator[Scan]:
        return iter(self.scans)

    @property
    def total_weight(self) -> float:
        return float(sum(s.weight for s in self.scans))

    def column_frequency(self) -> dict[str, float]:
        """Weighted fraction of scans that filter on each column."""
        total = self.total_weight or 1.0
        freq: dict[str, float] = defaultdict(float)
        for s in self.scans:
            for c in s.filtered_columns:
                freq[c] += s.weight
        return {c: w / total for c, w in sorted(freq.items(), key=lambda kv: -kv[1])}

    @classmethod
    def from_sql(
        cls,
        queries: Iterable[str | tuple[str, float]],
        table: str,
        schema: Schema | ColumnTypes | None = None,
        dialect: str | None = None,
        dimensions: Mapping[str, Dimension] | Iterable[Dimension] | None = None,
        max_in_list: int = 256,
    ) -> "Workload":
        """Parse SQL statements into scans of ``table`` (``name`` or ``db.name``).

        ``queries`` items are SQL strings or ``(sql, weight)`` pairs, e.g. execution counts
        or bytes-scanned weights. With a ``schema``, literals are coerced to each column's
        value domain and unknown columns are dropped; the advisor always passes one.

        ``dimensions`` (see :class:`~auto_iceberg_partitioner.joins.Dimension`) enables
        join-induced dynamic filters: equi-joins to a filtered dimension, and
        ``col IN (SELECT key FROM dim WHERE ...)`` semi-joins, become ``IN`` / range
        predicates on this table's join column.
        """
        target = [p.lower() for p in table.split(".")]
        if dimensions is not None and not isinstance(dimensions, Mapping):
            dimensions = {d.name: d for d in dimensions}
        columns = column_types(schema) if schema is not None else None
        scans: list[Scan] = []
        skipped: list[str] = []
        for item in queries:
            sql, weight = (item, 1.0) if isinstance(item, str) else (item[0], float(item[1]))
            try:
                trees = [t for t in sqlglot.parse(sql, read=dialect) if t is not None]
            except sqlglot.errors.ParseError as e:  # pragma: no cover - depends on input
                log.warning("skipping unparseable query: %s", e)
                skipped.append(sql)
                continue
            for tree in trees:
                found = _scans_from_tree(tree, target, columns, weight, sql, dimensions, max_in_list)
                for preds, projected, sig, dynamic in found:
                    if columns is not None:
                        preds = [q for p in preds if (q := _coerce(p, columns)) is not None]
                        dynamic = [q for p in dynamic if (q := _coerce(p, columns)) is not None]
                    scans.append(
                        Scan(
                            predicates=tuple(preds + dynamic),
                            projected_columns=frozenset(projected),
                            weight=weight,
                            signature=sig,
                            source=sql,
                            dynamic_columns=frozenset(p.column for p in dynamic),
                        )
                    )
        return cls(scans, skipped)
