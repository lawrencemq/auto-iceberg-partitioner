"""Dynamic (join-induced) filters: the paper's semi-join "dynamic filter predicates".

In a star-schema query such as::

    SELECT ... FROM sales JOIN date_dim ON s_sold_date_sk = d_date_sk WHERE d_year = 2024

the fact table has no literal predicate, yet engines prune it at runtime with the join keys
that survive the dimension filter (dynamic partition pruning / runtime filters). Given the
dimension's data, we evaluate its filter and turn the surviving keys into a predicate on
the fact column: ``IN (...)`` for small key sets, otherwise a ``BETWEEN min AND max`` range
(what min/max runtime filters provide).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow as pa
from pyiceberg import types as T

from . import values as V
from .model import Predicate
from .predicates import row_mask


class Dimension:
    """Rows of a (small) dimension table, used to derive dynamic filters."""

    def __init__(self, name: str, data: pa.Table, types: Mapping[str, T.IcebergType]):
        self.name = name.lower()
        self.data = data
        self.types = {k.lower(): v for k, v in types.items()}
        self._names = {n.lower(): n for n in data.column_names}
        self._encoded: dict[str, np.ndarray] = {}
        self._cache: dict[tuple, np.ndarray] = {}

    @classmethod
    def from_iceberg(cls, table: Any, name: str | None = None) -> "Dimension":
        from .workload import column_types

        name = name or table.name()[-1]
        return cls(name, table.scan().to_arrow(), column_types(table.schema()))

    @classmethod
    def from_arrow(cls, name: str, data: pa.Table) -> "Dimension":
        from pyiceberg.catalog import Catalog

        from .workload import column_types

        return cls(name, data, column_types(Catalog._convert_schema_if_needed(data.schema)))

    def column(self, name: str) -> np.ndarray:
        name = name.lower()
        arr = self._encoded.get(name)
        if arr is None:
            arr = self._encoded[name] = V.encode_array(self.data.column(self._names[name]), self.types[name])
        return arr

    def matching_keys(self, predicates: Sequence[Predicate], key: str) -> np.ndarray:
        """Distinct values of ``key`` on rows matching all ``predicates`` (nulls dropped)."""
        cache_key = (tuple(sorted(predicates, key=repr)), key.lower())
        hit = self._cache.get(cache_key)
        if hit is not None:
            return hit
        m = np.ones(self.data.num_rows, dtype=bool)
        for p in predicates:
            m &= row_mask(p, self.column(p.column))
        vals = self.column(key)[m]
        vals = vals[~V.null_mask(vals)]
        out = np.unique(vals.astype(str) if V.is_string_array(vals) else vals)
        self._cache[cache_key] = out
        return out


def dynamic_predicate(column: str, keys: np.ndarray, max_in_list: int) -> Predicate:
    """Runtime filter on the fact column from the surviving join keys."""
    vals = keys.tolist()
    if len(vals) == 0:
        # nothing survives the dimension filter: the join reads nothing
        return Predicate(column, "in", ())
    if len(vals) <= max_in_list:
        return Predicate(column, "in", tuple(vals))
    return Predicate(column, "between", (vals[0], vals[-1]))
