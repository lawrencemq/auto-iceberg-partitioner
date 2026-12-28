"""Row groups: pruning inside files.

Iceberg manifests carry one min/max per column and *file*; Parquet footers carry them per
*row group*, and readers (Spark's Iceberg reader, DuckDB, Trino) skip row groups whose
statistics rule a predicate out. A sort therefore pays twice: files with tight ranges are
skipped at planning, and inside the files that are read, row groups with tight ranges are
skipped at read time. With 512 MiB files and 128 MiB row groups that second level is about
four times finer.

The model mirrors the file level. ``RowGroups`` holds per-row-group statistics as a
``FileSet`` whose partition values are inherited from the parent file, so the same
predicate code evaluates both. The baseline reads real footers (``read_row_groups``);
shadow files are split into simulated row groups (``simulate.simulate_layout``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from . import values as V
from .metadata import ColumnInfo, FileSet

log = logging.getLogger(__name__)

DEFAULT_ROW_GROUP_BYTES = 128 * 1024 * 1024  # Iceberg's write.parquet.row-group-size-bytes


@dataclass
class RowGroups:
    """Per-row-group statistics of a ``FileSet``: ``stats[j]`` is a row group of file ``parent[j]``.

    Files whose footer was not read stand as one row group carrying the file's statistics,
    so they prune exactly as at the file level (never better).
    """

    parent: np.ndarray
    stats: FileSet
    read_files: int  # files whose footers were read (or simulated)

    @property
    def rows_per_row_group(self) -> float:
        """Rows per row group, bytes-weighted: what a writer of this table produces."""
        rows, b = self.stats.rows, self.stats.bytes
        return float((rows * b).sum() / b.sum()) if b.sum() > 0 else float(np.median(rows))

    @property
    def mean_per_file(self) -> float:
        return len(self.parent) / max(len(np.unique(self.parent)), 1)


def inherit(files: FileSet, parent: np.ndarray) -> FileSet:
    """A FileSet for row groups of ``files``: partition values and (as a fallback) column
    statistics come from each row group's file. Rows and bytes are the caller's to set."""
    out = FileSet(rows=files.rows[parent].copy(), bytes=files.bytes[parent].copy(), types=files.types)
    for c in files.lo:
        out.lo[c], out.hi[c] = files.lo[c][parent].copy(), files.hi[c][parent].copy()
        out.nulls[c] = files.nulls[c][parent].copy()
    out.buckets = {k: v[parent] for k, v in files.buckets.items()}
    out.partitioned = {k: v[parent] for k, v in files.partitioned.items()}
    out.partition_transforms = {k: v[parent] for k, v in files.partition_transforms.items()}
    return out


def whole_files(files: FileSet) -> RowGroups:
    """Each file as one row group: row-group pruning equals file pruning."""
    parent = np.arange(len(files))
    return RowGroups(parent, inherit(files, parent), 0)


def read_row_groups(
    table: Any,
    tasks: Sequence[Any],
    files: FileSet,
    columns: Mapping[str, ColumnInfo],
    max_files: int | None = 2_000,
    wanted: Sequence[str] | None = None,
) -> RowGroups:
    """Row-group statistics from the Parquet footers of the table's data files.

    One footer read per file (a ranged GET on object storage); past ``max_files`` the
    remaining files stand as whole files. ``wanted`` limits the columns decoded (all by
    default). Row-group bytes are compressed column-chunk sizes, scaled so a file's row
    groups add up to its size (the footer is spread over them).
    """
    import pyarrow.parquet as pq
    from pyiceberg.io.pyarrow import parquet_path_to_id_mapping

    by_id = {c.field_id: c for c in columns.values() if wanted is None or c.name in wanted}
    path_to_id = parquet_path_to_id_mapping(table.schema())
    n = len(files)
    order = np.argsort(-files.bytes, kind="stable")  # big files first: most bytes covered
    read = set(order[: n if max_files is None else max_files].tolist())

    parent: list[int] = []
    rows: list[float] = []
    nbytes: list[float] = []
    lo: dict[str, list] = {c.name: [] for c in by_id.values()}
    hi: dict[str, list] = {c.name: [] for c in by_id.values()}
    nulls: dict[str, list] = {c.name: [] for c in by_id.values()}
    got = 0
    for i, task in enumerate(tasks):
        md = None
        if i in read:
            try:
                with table.io.new_input(task.file.file_path).open() as fh:
                    md = pq.ParquetFile(fh).metadata
                got += 1
            except Exception as e:  # unreadable footer: fall back to the file's own stats
                log.warning("cannot read footer of %s: %s", task.file.file_path, e)
        if md is None or md.num_row_groups == 0:
            parent.append(i)
            rows.append(files.rows[i])
            nbytes.append(files.bytes[i])
            for c in by_id.values():
                lo[c.name].append(files.lo[c.name][i])
                hi[c.name].append(files.hi[c.name][i])
                nulls[c.name].append(files.nulls[c.name][i])
            continue
        sizes = []
        for r in range(md.num_row_groups):
            rg = md.row_group(r)
            parent.append(i)
            rows.append(float(rg.num_rows))
            sizes.append(float(sum(rg.column(j).total_compressed_size for j in range(rg.num_columns))))
            seen = set()
            for j in range(rg.num_columns):
                cc = rg.column(j)
                c = by_id.get(path_to_id.get(cc.path_in_schema, -1))
                if c is None:
                    continue
                seen.add(c.name)
                st = cc.statistics
                vlo, vhi = FileSet.unknown_bounds(c.kind, 1)
                vlo, vhi, vn = vlo[0], vhi[0], -1
                if st is not None:
                    if st.has_min_max:
                        try:
                            a, b = V.encode_literal(st.min, c.type), V.encode_literal(st.max, c.type)
                        except (TypeError, ValueError):
                            a = b = None
                        if a is not None and b is not None and not (isinstance(a, float) and np.isnan(a)):
                            vlo, vhi = a, b
                    if st.has_null_count:
                        vn = int(st.null_count)
                lo[c.name].append(vlo)
                hi[c.name].append(vhi)
                nulls[c.name].append(vn)
            for c in by_id.values():
                if c.name not in seen:  # column absent from this file (added later): no stats
                    a, b = FileSet.unknown_bounds(c.kind, 1)
                    lo[c.name].append(a[0])
                    hi[c.name].append(b[0])
                    nulls[c.name].append(-1)
        total = sum(sizes)
        scale = files.bytes[i] / total if total > 0 else 0.0
        nbytes.extend(s * scale if total > 0 else files.bytes[i] / len(sizes) for s in sizes)

    p = np.asarray(parent, dtype=np.int64)
    stats = inherit(files, p)
    stats.rows = np.asarray(rows, dtype=np.float64)
    stats.bytes = np.asarray(nbytes, dtype=np.float64)
    for c in by_id.values():
        dtype = object if c.kind == V.STRING else np.float64
        stats.lo[c.name] = np.asarray(lo[c.name], dtype=dtype)
        stats.hi[c.name] = np.asarray(hi[c.name], dtype=dtype)
        stats.nulls[c.name] = np.asarray(nulls[c.name], dtype=np.int64)
    return RowGroups(p, stats, got)
