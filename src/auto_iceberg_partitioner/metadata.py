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
    # Merge-on-read: per data file, the bytes of delete files a scan of it must also read
    # (a delete file shared by k data files counts 1/k against each), and the rows those
    # deletes remove. None: no delete files (copy-on-write, or simulated compacted files).
    delete_bytes: np.ndarray | None = None
    deleted_rows: np.ndarray | None = None
    # Row-group statistics inside the files (``rowgroups.RowGroups``); None: files only.
    row_groups: Any = None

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

    @property
    def live_rows(self) -> np.ndarray:
        """Rows per file once deletes are applied."""
        if self.deleted_rows is None:
            return self.rows
        return np.maximum(self.rows - self.deleted_rows, 0.0)

    @property
    def live_bytes(self) -> float:
        """Data bytes of the live rows: what the table would occupy once compacted."""
        if self.deleted_rows is None:
            return self.total_bytes
        share = np.divide(self.live_rows, self.rows, out=np.ones(len(self)), where=self.rows > 0)
        return float((self.bytes * share).sum())

    def scan_bytes(self, mask: np.ndarray | None = None) -> float:
        """Bytes a scan of the files in ``mask`` reads: data files plus their delete files."""
        b = self.bytes if self.delete_bytes is None else self.bytes + self.delete_bytes
        return float(b.sum() if mask is None else b[mask].sum())

    @property
    def has_deletes(self) -> bool:
        return self.delete_bytes is not None and bool((self.delete_bytes > 0).any())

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
        self.deletes = DeleteStats.empty(len(files))

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_table(cls, table: Any) -> "TableProfile":
        schema = table.schema()
        columns = {
            name: ColumnInfo(name, f.field_id, f.field_type, V.kind_of(f.field_type))
            for name, f in V.leaf_fields(schema.fields)
            if V.kind_of(f.field_type) != V.UNSUPPORTED
        }
        types = {c.name: c.type for c in columns.values()}
        tasks, eq_deletes = plan_tasks(table) if table.current_snapshot() else ([], [])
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

        deletes = DeleteStats.from_tasks(tasks, eq_deletes)
        if deletes.files:
            files.delete_bytes, files.deleted_rows = deletes.per_file_bytes, deletes.per_file_rows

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
        prof = cls(table, columns, files, tasks, column_bytes, current, changes, target, snaps)
        prof.deletes = deletes
        return prof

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
        """Live rows: data-file record counts less the rows delete files remove."""
        return float(self.files.live_rows.sum())

    @property
    def total_bytes(self) -> float:
        """Data bytes of the live rows: the size a rewrite would produce."""
        return self.files.live_bytes

    @property
    def num_files(self) -> int:
        return len(self.files)

    @property
    def bytes_per_row(self) -> float:
        rows = self.files.total_rows
        return self.files.total_bytes / rows if rows else 0.0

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


# --------------------------------------------------------------------------- delete files


def plan_tasks(table: Any) -> tuple[list, list]:
    """Data-file scan tasks with their positional delete files, plus equality delete files.

    pyiceberg plans positional deletes (and deletion vectors) but refuses equality deletes
    (written by Flink and other CDC writers). Then the manifests are planned again with the
    equality-delete entries set aside, returned as ``(data_file, sequence_number)`` pairs.
    """
    try:
        return list(table.scan().plan_files()), []
    except (ValueError, NotImplementedError) as e:
        if "equality delete" not in str(e).lower():
            raise
    from pyiceberg.manifest import DataFileContent
    from pyiceberg.table import ManifestGroupPlanner

    eq: list = []

    def keep(entry) -> bool:
        if entry.data_file.content == DataFileContent.EQUALITY_DELETES:
            eq.append((entry.data_file, entry.sequence_number))
            return False
        return True

    snapshot = table.current_snapshot()
    planner = ManifestGroupPlanner(table.metadata, table.io)
    tasks = list(planner.plan_files(snapshot.manifests(table.io), manifest_entry_filter=keep))
    return tasks, eq


def _delete_size(d: Any) -> float:
    """On-disk bytes of a delete file; a deletion vector counts only its own blob."""
    size = getattr(d, "content_size_in_bytes", None)
    return float(size if size else d.file_size_in_bytes)


@dataclass
class DeleteStats:
    """Merge-on-read delete files, and their weight on each data file's scans."""

    files: int
    position_files: int
    equality_files: int
    bytes: float
    rows: float  # delete records (positions or equality keys)
    per_file_bytes: np.ndarray
    per_file_rows: np.ndarray

    @classmethod
    def empty(cls, n: int) -> "DeleteStats":
        return cls(0, 0, 0, 0.0, 0.0, np.zeros(n), np.zeros(n))

    @classmethod
    def from_tasks(cls, tasks: list, eq_deletes: list) -> "DeleteStats":
        """Attribute delete files to the data files they apply to.

        Positional deletes and deletion vectors are those pyiceberg matched to each data file.
        Equality deletes apply to data files of the same spec and partition (all data files for
        an unpartitioned delete), as Iceberg defines; data sequence numbers are not available
        per task here, so older-than checks are skipped (an over-estimate for new data files).
        A delete file shared by k data files counts 1/k of its bytes and records against each;
        each equality-delete record is taken to remove one row.
        """
        n = len(tasks)
        out = cls.empty(n)
        refs: dict[str, list[int]] = {}
        meta: dict[str, Any] = {}
        for i, t in enumerate(tasks):
            for d in getattr(t, "delete_files", None) or ():
                refs.setdefault(d.file_path, []).append(i)
                meta[d.file_path] = d
        out.position_files = len(refs)
        for path, idx in refs.items():
            d = meta[path]
            out.per_file_bytes[idx] += _delete_size(d) / len(idx)
            out.per_file_rows[idx] += float(d.record_count) / len(idx)
            out.bytes += _delete_size(d)
            out.rows += float(d.record_count)
        if eq_deletes:
            groups: dict[tuple, list[int]] = {}
            for i, t in enumerate(tasks):
                groups.setdefault((t.file.spec_id, _partition_key(t.file.partition)), []).append(i)
            for d, _seq in eq_deletes:
                key = (d.spec_id, _partition_key(d.partition))
                idx = groups.get(key)
                if idx is None or len(_partition_key(d.partition)) == 0:
                    idx = list(range(n))  # unpartitioned delete: every data file
                if not idx:
                    continue
                out.per_file_bytes[idx] += _delete_size(d) / len(idx)
                out.per_file_rows[idx] += float(d.record_count) / len(idx)
                out.bytes += _delete_size(d)
                out.rows += float(d.record_count)
            out.equality_files = len(eq_deletes)
        out.files = out.position_files + out.equality_files
        if n:
            rows = np.array([t.file.record_count for t in tasks], dtype=np.float64)
            out.per_file_rows = np.minimum(out.per_file_rows, rows)
        return out

    def describe(self, data_rows: float) -> str:
        share = self.rows / data_rows if data_rows else 0.0
        kinds = ", ".join(k for k, v in (("positional", self.position_files),
                                          ("equality", self.equality_files)) if v)
        return (f"merge-on-read: {self.files:,} delete files ({kinds}), {self.bytes / 2**20:,.1f} MiB, "
                f"~{share:.1%} of rows deleted")


def _partition_key(partition: Any) -> tuple:
    if partition is None:
        return ()
    try:
        return tuple(partition)
    except TypeError:  # pragma: no cover - Record without iteration
        return tuple(getattr(partition, "_data", ()))
