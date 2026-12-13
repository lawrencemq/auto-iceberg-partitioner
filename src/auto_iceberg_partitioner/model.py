"""Core data model: predicates, scans and candidate layouts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

OPS = frozenset(
    {"eq", "lt", "le", "gt", "ge", "in", "between", "is_null", "not_null", "starts_with"}
)
POINT_OPS = frozenset({"eq", "in", "is_null"})


@dataclass(frozen=True)
class Predicate:
    """A single-column predicate. ``values`` are in the column's value domain (see ``values``)."""

    column: str
    op: str
    values: tuple = ()

    def __post_init__(self) -> None:
        if self.op not in OPS:
            raise ValueError(f"unknown predicate op {self.op!r}")

    def __str__(self) -> str:
        if self.op in ("is_null", "not_null"):
            return f"{self.column} {self.op.replace('_', ' ')}"
        if self.op == "between":
            return f"{self.column} between {self.values[0]!r} and {self.values[1]!r}"
        if self.op == "in":
            return f"{self.column} in {list(self.values)!r}"
        sym = {"eq": "=", "lt": "<", "le": "<=", "gt": ">", "ge": ">=", "starts_with": "starts_with"}
        return f"{self.column} {sym[self.op]} {self.values[0]!r}"


@dataclass(frozen=True)
class Scan:
    """One table scan: a conjunction of predicates plus the columns it reads."""

    predicates: tuple[Predicate, ...]
    projected_columns: frozenset[str]
    weight: float = 1.0
    signature: str = ""
    source: str = field(default="", compare=False, repr=False)
    dynamic_columns: frozenset[str] = frozenset()  # columns filtered only via joins

    @property
    def filtered_columns(self) -> frozenset[str]:
        return frozenset(p.column for p in self.predicates)

    def predicates_on(self, column: str) -> tuple[Predicate, ...]:
        return tuple(p for p in self.predicates if p.column == column)


_TRANSFORM_RE = re.compile(r"^(identity|year|month|day|hour|bucket\[(\d+)\]|truncate\[(\d+)\])$")


def parse_transform(s: str) -> tuple[str, int | None]:
    m = _TRANSFORM_RE.match(s)
    if not m:
        raise ValueError(f"unsupported transform {s!r}")
    if m.group(2):
        return "bucket", int(m.group(2))
    if m.group(3):
        return "truncate", int(m.group(3))
    return m.group(1), None


@dataclass(frozen=True)
class PartitionFieldSpec:
    column: str
    transform: str = "identity"  # Iceberg string form: identity, day, bucket[16], truncate[4], ...

    def __post_init__(self) -> None:
        parse_transform(self.transform)

    def __str__(self) -> str:
        name, param = parse_transform(self.transform)
        if name == "identity":
            return self.column
        if param is not None:
            return f"{name}({param}, {self.column})"
        return f"{name}({self.column})"


@dataclass(frozen=True)
class SortSpec:
    columns: tuple[str, ...]
    strategy: str = "linear"  # "linear" (ORDER BY) or "zorder"

    def __post_init__(self) -> None:
        if self.strategy not in ("linear", "zorder"):
            raise ValueError(f"unknown sort strategy {self.strategy!r}")
        if not self.columns:
            raise ValueError("SortSpec needs at least one column")

    def __str__(self) -> str:
        if self.strategy == "zorder" and len(self.columns) > 1:
            return f"zorder({', '.join(self.columns)})"
        return ", ".join(self.columns)


@dataclass(frozen=True)
class Layout:
    """A candidate physical layout: an Iceberg partition spec plus a write ordering."""

    partition: tuple[PartitionFieldSpec, ...] = ()
    sort: SortSpec | None = None

    @property
    def is_trivial(self) -> bool:
        return not self.partition and self.sort is None

    @property
    def columns(self) -> tuple[str, ...]:
        cols: list[str] = [p.column for p in self.partition]
        if self.sort:
            cols += [c for c in self.sort.columns if c not in cols]
        return tuple(cols)

    @property
    def key(self) -> str:
        return str(self)

    @property
    def is_zorder(self) -> bool:
        return self.sort is not None and self.sort.strategy == "zorder" and len(self.sort.columns) > 1

    @property
    def kind(self) -> str:
        """Maintenance class, cheapest first: see :data:`LAYOUT_KINDS`."""
        if self.is_trivial:
            return "none"
        if self.is_zorder:
            return "zorder"
        if self.sort is None:
            return "partition"
        return "partition+sort" if self.partition else "sort"

    @property
    def maintenance_rank(self) -> int:
        """0 = partition only (writers route rows; no sort), up to 3 = z-order (most compute to
        write and to keep clustered through compaction)."""
        return LAYOUT_KINDS.index(self.kind)

    def __str__(self) -> str:
        part = ", ".join(str(p) for p in self.partition) or "-"
        sort = str(self.sort) if self.sort else "-"
        return f"partition by [{part}] sort by [{sort}]"


# Layout kinds by maintenance cost. Partitioning is kept for free by every writer (rows are
# routed to their partition); a sort must be re-applied by writers and by sort compactions;
# z-order (multi-dimensional clustering, the paper's CLUSTER BY analogue) costs the most.
LAYOUT_KINDS = ("none", "partition", "partition+sort", "sort", "zorder")


def unique_layouts(layouts: Iterable[Layout]) -> list[Layout]:
    seen: dict[str, Layout] = {}
    for layout in layouts:
        seen.setdefault(layout.key, layout)
    return list(seen.values())
