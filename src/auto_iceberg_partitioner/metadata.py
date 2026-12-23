"""Table profile from Iceberg metadata: file-level column stats, layout history, write activity."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
from pyiceberg import types as T
from pyiceberg.conversions import from_bytes
from pyiceberg.transforms import BucketTransform, IdentityTransform, VoidTransform

from . import values as V
from .model import Layout, PartitionFieldSpec, Scan, SortSpec

DEFAULT_TARGET_FILE_SIZE = 512 * 1024 * 1024


@dataclass
class ColumnInfo:
    name: str
    field_id: int
    type: T.IcebergType
    kind: str


@dataclass
class FileSet:
    """Vectorized per-file statistics, for real files or simulated "shadow" files.

    Unknown bounds are -inf/+inf (numeric) or STR_MIN/STR_MAX (string), so they never prune.
    Unknown null counts are -1.
    """

    rows: np.ndarray
    bytes: np.ndarray
    types: dict[str, T.IcebergType]
    lo: dict[str, np.ndarray] = field(default_factory=dict)
    hi: dict[str, np.ndarray] = field(default_factory=dict)
    nulls: dict[str, np.ndarray] = field(default_factory=dict)
    # (column, num_buckets) -> bucket id per file (-1: file not bucketed this way)
    buckets: dict[tuple[str, int], np.ndarray] = field(default_factory=dict)
    # column -> per file: is the file's partition spec a transform of this column?
    partitioned: dict[str, np.ndarray] = field(default_factory=dict)
    # (column, transform) -> per file: is the file partitioned by this transform of the column?
    # e.g. ("sold_date_sk", "truncate[7]"). Lets join filters be tested on partition values.
    partition_transforms: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)

    def partitioned_on(self, column: str) -> np.ndarray:
        got = self.partitioned.get(column)
        return got if got is not None else np.zeros(len(self), dtype=bool)

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def total_rows(self) -> float:
        return float(self.rows.sum())

    @property
    def total_bytes(self) -> float:
        return float(self.bytes.sum())

    @staticmethod
    def unknown_bounds(kind: str, n: int) -> tuple[np.ndarray, np.ndarray]:
        if kind == V.STRING:
            return np.full(n, V.STR_MIN, dtype=object), np.full(n, V.STR_MAX, dtype=object)
        return np.full(n, -np.inf), np.full(n, np.inf)


def _iceberg_transform_str(transform: Any) -> str | None:
    if isinstance(transform, VoidTransform):
        return None
    return str(transform)


class TableProfile:
    """Everything the advisor needs to know about a table, read from its metadata."""

    def __init__(
        self,
        table: Any,
        columns: dict[str, ColumnInfo],
        files: FileSet,
        tasks: list,
        column_bytes: dict[int, float],
        current_layout: Layout,
        layout_changes: int,
        target_file_size_bytes: int,
        snapshots: list[tuple[int, float]],
    ):
        self.table = table
        self.columns = columns
        self.files = files
        self.tasks = tasks
        self.column_bytes = column_bytes
        self.current_layout = current_layout
        self.layout_changes = layout_changes
        self.target_file_size_bytes = target_file_size_bytes
        self.snapshots = snapshots  # (timestamp_ms, added bytes)

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_table(cls, table: Any) -> "TableProfile":
        schema = table.schema()
        columns = {
            f.name.lower(): ColumnInfo(f.name.lower(), f.field_id, f.field_type, V.kind_of(f.field_type))
            for f in schema.fields
            if V.kind_of(f.field_type) != V.UNSUPPORTED
        }
        types = {c.name: c.type for c in columns.values()}
        tasks = list(table.scan().plan_files()) if table.current_snapshot() else []
        n = len(tasks)

        rows = np.array([t.file.record_count for t in tasks], dtype=np.float64)
        sizes = np.array([t.file.file_size_in_bytes for t in tasks], dtype=np.float64)
        files = FileSet(rows=rows, bytes=sizes, types=types)
        for c in columns.values():
            files.lo[c.name], files.hi[c.name] = FileSet.unknown_bounds(c.kind, n)
            files.nulls[c.name] = np.full(n, -1, dtype=np.int64)

        specs = table.specs()
        column_bytes: dict[int, float] = {}
        for i, task in enumerate(tasks):
            f = task.file
            lower = f.lower_bounds or {}
            upper = f.upper_bounds or {}
            nulls = f.null_value_counts or {}
            for c in columns.values():
                fid = c.field_id
                if fid in lower:
                    v = V.encode_bound(from_bytes(c.type, lower[fid]), c.type)
                    if v is not None:
                        files.lo[c.name][i] = v
                if fid in upper:
                    v = V.encode_bound(from_bytes(c.type, upper[fid]), c.type)
                    if v is not None:
                        files.hi[c.name][i] = v
                if fid in nulls:
                    files.nulls[c.name][i] = nulls[fid]
            for fid, size in (f.column_sizes or {}).items():
                column_bytes[fid] = column_bytes.get(fid, 0.0) + float(size)
            spec = specs.get(f.spec_id)
            if spec is None:
                continue
            for pos, pf in enumerate(spec.fields):
                if isinstance(pf.transform, VoidTransform):
                    continue
                col = schema.find_column_name(pf.source_id)
                if col is None:
                    continue
                files.partitioned.setdefault(col.lower(), np.zeros(n, dtype=bool))[i] = True
                tr = _iceberg_transform_str(pf.transform)
                if tr is not None:
                    key = (col.lower(), tr)
                    files.partition_transforms.setdefault(key, np.zeros(n, dtype=bool))[i] = True
                if isinstance(pf.transform, BucketTransform):
                    key = (col.lower(), pf.transform.num_buckets)
                    arr = files.buckets.setdefault(key, np.full(n, -1, dtype=np.int64))
                    val = f.partition[pos]
                    if val is not None:
                        arr[i] = int(val)

        current = cls._current_layout(table)
        md = table.metadata
        changes = max(0, len(md.partition_specs) - 1) + max(0, len(md.sort_orders) - 1)
        props = md.properties or {}
        target = int(props.get("write.target-file-size-bytes", DEFAULT_TARGET_FILE_SIZE))
        snaps = []
        for s in md.snapshots:
            added = 0.0
            if s.summary is not None:
                try:
                    added = float(s.summary["added-files-size"])
                except (KeyError, TypeError, ValueError):
                    added = 0.0
            snaps.append((int(s.timestamp_ms), added))
        return cls(table, columns, files, tasks, column_bytes, current, changes, target, snaps)

    @staticmethod
    def _current_layout(table: Any) -> Layout:
        schema = table.schema()
        parts = []
        for pf in table.spec().fields:
            tr = _iceberg_transform_str(pf.transform)
            col = schema.find_column_name(pf.source_id)
            if tr is None or col is None:
                continue
            try:
                parts.append(PartitionFieldSpec(col.lower(), tr))
            except ValueError:
                continue
        sort = None
        cols = []
        for sf in table.sort_order().fields:
            if not isinstance(sf.transform, IdentityTransform):
                continue
            col = schema.find_column_name(sf.source_id)
            if col:
                cols.append(col.lower())
        if cols:
            sort = SortSpec(tuple(cols), "linear")
        return Layout(tuple(parts), sort)

    # ------------------------------------------------------------------ derived stats

    @property
    def table_uuid(self) -> str:
        return str(self.table.metadata.table_uuid)

    @property
    def types(self) -> dict[str, T.IcebergType]:
        return self.files.types

    @property
    def total_rows(self) -> float:
        return self.files.total_rows

    @property
    def total_bytes(self) -> float:
        return self.files.total_bytes

    @property
    def num_files(self) -> int:
        return len(self.files)

    @property
    def bytes_per_row(self) -> float:
        return self.total_bytes / self.total_rows if self.total_rows else 0.0

    @property
    def observed_rows_per_file(self) -> float | None:
        """Typical rows in a full-size file: median of the larger half of files.

        Writers size files by their own measure (on-disk bytes, in-memory bytes, ...), so
        the rows a full file really holds is better learned from the table than from
        ``write.target-file-size-bytes``.
        """
        if self.num_files == 0:
            return None
        rows = np.sort(self.files.rows)[::-1]
        top = rows[: max(1, (len(rows) + 1) // 2)]
        return float(np.median(top))

    @property
    def target_rows_per_file(self) -> float | None:
        """Rows in a file of ``write.target-file-size-bytes``, at the table's on-disk row size."""
        if not self.bytes_per_row:
            return None
        return max(1.0, self.target_file_size_bytes / self.bytes_per_row)

    def has_small_files(self, fraction: float = 0.1) -> bool:
        """Streaming-style tables: even the larger files are far below the target size."""
        observed, target = self.observed_rows_per_file, self.target_rows_per_file
        return bool(observed and target and self.num_files > 1 and observed < fraction * target)

    def rows_per_file(self, override: float | None = None, small_file_fraction: float = 0.1) -> float:
        """Rows per data file a re-layout would produce.

        Normally learned from the table's full-size files. If the files are tiny compared with
        the target size (micro-batch streaming), a re-layout implies compaction, so candidates
        are simulated at the target size instead.
        """
        if override:
            return float(override)
        observed = self.observed_rows_per_file
        if observed and self.num_files > 1:
            if self.has_small_files(small_file_fraction):
                return float(self.target_rows_per_file)
            return observed
        return self.target_rows_per_file or 1.0

    def full_file_bytes(self, rows_per_file: float) -> float:
        return rows_per_file * self.bytes_per_row

    def bytes_written(self, window_days: float, now_ms: int | None = None) -> float:
        now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        start = now_ms - window_days * 86_400_000
        return float(sum(b for ts, b in self.snapshots if start <= ts <= now_ms))

    def colproj(self, scan: Scan) -> float:
        """Fraction of the table's bytes a scan reads due to column projection (``ColProj``)."""
        total = sum(self.column_bytes.values())
        if total <= 0:
            if not self.columns:
                return 1.0
            return min(1.0, len(scan.projected_columns) / len(self.columns)) or 1.0
        read = sum(
            self.column_bytes.get(self.columns[c].field_id, 0.0)
            for c in scan.projected_columns
            if c in self.columns
        )
        return float(read / total) if read > 0 else 1.0 / max(1, len(self.columns))

    def column_info(self) -> Mapping[str, ColumnInfo]:
        return self.columns
