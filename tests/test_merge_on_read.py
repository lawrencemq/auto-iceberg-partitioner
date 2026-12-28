"""Merge-on-read tables: delete files in the profile, the sample and the replayed cost.

Positional deletes written by Spark are covered in ``test_spark.py``. Equality deletes come
from Flink and other CDC writers; neither Spark nor pyiceberg writes them, so here one is
committed by hand through pyiceberg's snapshot API. pyiceberg's own scan planning refuses
such tables; the profile plans around them.
"""

from __future__ import annotations

import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pyiceberg import types as T
from pyiceberg.manifest import DataFile, DataFileContent, FileFormat
from pyiceberg.typedef import Record

from auto_iceberg_partitioner import Advisor, AdvisorConfig, TableProfile, Workload, bench
from auto_iceberg_partitioner.metadata import FileSet
from auto_iceberg_partitioner.replay import replay
from auto_iceberg_partitioner.simulate import Sample


def _equality_delete(table, path: str, ids: list[int]) -> None:
    pq.write_table(pa.table({"id": pa.array(ids, pa.int64())}), path)
    df = DataFile.from_args(
        content=DataFileContent.EQUALITY_DELETES, file_path=path, file_format=FileFormat.PARQUET,
        partition=Record(), record_count=len(ids), file_size_in_bytes=os.path.getsize(path),
        equality_ids=[1], column_sizes={}, value_counts={}, null_value_counts={},
        nan_value_counts={}, lower_bounds={}, upper_bounds={},
    )
    df.spec_id = 0
    with table.transaction() as tx, tx.update_snapshot().fast_append() as fa:
        fa.append_data_file(df)


@pytest.fixture(scope="module")
def eq_table(catalog, tmp_path_factory):
    n = 20_000
    data = pa.table({
        "id": pa.array(np.arange(n), pa.int64()),
        "day": pa.array(np.arange(n) // 1000, pa.int64()),
        "v": pa.array(np.arange(n) % 7, pa.int64()),
    })
    bench.write_table(catalog, "bench.mor_eq", [data], None, rows_per_file=1000)
    t = catalog.load_table("bench.mor_eq")
    root = tmp_path_factory.mktemp("eqdel")
    for k in range(3):
        _equality_delete(t, str(root / f"eq{k}.parquet"), list(range(k * 100, k * 100 + 50)))
        t = catalog.load_table("bench.mor_eq")
    return t


def test_equality_deletes_are_planned_around(eq_table):
    with pytest.raises(ValueError, match="equality deletes"):
        list(eq_table.scan().plan_files())  # pyiceberg refuses the table ...
    prof = TableProfile.from_table(eq_table)  # ... the profile does not
    assert prof.num_files == 20
    assert prof.deletes.equality_files == 3 and prof.deletes.position_files == 0
    assert prof.files.total_rows == 20_000
    assert prof.total_rows == pytest.approx(20_000 - 150)
    # an unpartitioned equality delete applies to every data file
    assert (prof.files.delete_bytes > 0).all()
    assert prof.files.scan_bytes() == pytest.approx(prof.files.total_bytes + prof.deletes.bytes)


def test_advisor_runs_on_equality_delete_tables(eq_table):
    prof = TableProfile.from_table(eq_table)
    cfg = AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()))
    sql = [f"SELECT sum(v) FROM t WHERE day = {d}" for d in range(0, 20, 4)]
    rec = Advisor(eq_table, sql, table_name="t", dialect="spark", now_ms=0, config=cfg).recommend()
    note = next(n for n in rec.notes if "merge-on-read" in n)
    assert "3 delete files (equality)" in note and "matched by partition only" in note
    assert rec.stats["delete_files"] == 3
    # The sample is drawn from data files; equality-deleted rows are not removed (stated).
    sample = Sample.from_table(prof, ["day"], float("inf"), 10**9)
    assert sample.num_rows == 20_000


def _files(deleted, delete_bytes):
    f = FileSet(rows=np.full(4, 100.0), bytes=np.full(4, 1000.0), types={"k": T.LongType()})
    f.lo["k"], f.hi["k"] = np.array([0.0, 100, 200, 300]), np.array([99.0, 199, 299, 399])
    f.nulls["k"] = np.zeros(4, dtype=np.int64)
    if deleted is not None:
        f.deleted_rows, f.delete_bytes = np.asarray(deleted, float), np.asarray(delete_bytes, float)
    return f


def test_replay_charges_delete_files_against_live_data():
    wl = Workload.from_sql(["SELECT * FROM t WHERE k < 100", "SELECT * FROM t"], "t",
                           _schema(), dialect="spark")
    clean = replay(wl, _files(None, None), np.ones(2))
    np.testing.assert_allclose(clean.bytes_fraction, [0.25, 1.0])
    # half of file 0's rows deleted; each file carries 100 bytes of delete files
    mor = _files([50, 0, 0, 0], [100, 100, 100, 100])
    assert mor.live_bytes == pytest.approx(3500)
    got = replay(wl, mor, np.ones(2))
    np.testing.assert_allclose(got.bytes_fraction, [1100 / 3500, 4400 / 3500])
    assert got.bytes_fraction[1] > 1  # a full scan reads more than the live data


def _schema():
    from pyiceberg.schema import Schema
    from pyiceberg.types import NestedField

    return Schema(NestedField(1, "k", T.LongType()))
