"""The engine interface shared by Spark, DuckDB and Trino benches."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import pyarrow as pa

from ..model import Layout


@dataclass
class ScanMetrics:
    """What an engine read from one table for one query."""

    files_read: int
    files_skipped: int
    bytes_read: float  # data file bytes of the files read
    total_bytes: float  # data file bytes of the table's current snapshot

    @property
    def total_files(self) -> int:
        return self.files_read + self.files_skipped

    @property
    def bytes_fraction(self) -> float:
        return self.bytes_read / self.total_bytes if self.total_bytes else 1.0


class Engine(ABC):
    """An execution engine that can write Iceberg tables and report scan pruning."""

    name: str = "engine"
    dialect: str = ""  # sqlglot dialect of the engine's SQL
    dynamic_filter_scope: str = "stats"  # what join filters prune: "partition" or "stats"

    @abstractmethod
    def write_table(
        self,
        name: str,
        data: pa.Table | Sequence[pa.Table],
        layout: Layout | None = None,
        *,
        target_file_bytes: int | None = None,
        compact: bool = True,
    ) -> Any:
        """(Re)create table ``name`` holding ``data`` in ``layout``; one append per batch.

        ``compact`` runs the engine's compaction afterwards (bin-pack, or the layout's sort),
        so files reach the target size as they would after routine maintenance.
        Returns the table as a pyiceberg ``Table`` (what :class:`Advisor` reads).
        """

    @abstractmethod
    def load_table(self, name: str) -> Any:
        """The table's current state as a pyiceberg ``Table``."""

    @abstractmethod
    def execute(self, statements: Iterable[str]) -> None:
        """Run SQL statements (e.g. ``Recommendation.to_sql(engine.name, ...)``)."""

    @abstractmethod
    def scan_metrics(self, sql: str, table: str) -> ScanMetrics:
        """Run ``sql`` and report what the engine read from ``table``."""

    # ------------------------------------------------------------------ timing

    def run_query(self, sql: str, table: str) -> None:
        """Run ``sql`` to completion, reading ``table`` as the engine reads Iceberg (for timing)."""
        raise NotImplementedError(f"{self.name} cannot time queries")

    def full_scan(self, name: str) -> None:
        """Read every column of every row of ``name``: the unit of the cost model."""
        raise NotImplementedError(f"{self.name} cannot time full scans")

    def copy_table(self, src: str, dst: str, *, num_files: int | None = None) -> Any:
        """(Re)create ``dst`` as an unpartitioned, unsorted copy of ``src``'s rows with its
        ``write.*`` properties, in ``num_files`` files if given (for calibration rewrites)."""
        raise NotImplementedError(f"{self.name} cannot copy tables")

    def apply(self, name: str, layout: Layout, *, current: Layout | None = None) -> Any:
        """Move table ``name`` to ``layout`` with this engine's DDL, rewriting existing files."""
        from .. import ddl
        from ..metadata import TableProfile

        cur = current if current is not None else TableProfile.from_table(self.load_table(name)).current_layout
        render = {"spark": ddl.spark_sql, "trino": ddl.trino_sql}[self.name]
        self.execute(render(self.qualified(name), cur, layout, True))
        return self.load_table(name)

    def register(self, name: str, data: pa.Table) -> None:
        """Make ``data`` queryable as ``name`` (dimension tables for joins)."""
        raise NotImplementedError

    def qualified(self, name: str) -> str:
        """The identifier the engine's DDL should use for table ``name``."""
        return name

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()
