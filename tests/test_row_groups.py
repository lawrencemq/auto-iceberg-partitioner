"""Row-group pruning: footers, simulated row groups, and pyarrow's own statistics filter.

Files of 4,000 rows are written in row groups of 500, so a sort leaves each row group a
narrow slice of the sort key: a range filter reads one or two row groups of a file. The
ground truth is independent of the model: pyiceberg plans the files, and pyarrow's Parquet
statistics filter (``split_by_row_group``) picks the row groups.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

from auto_iceberg_partitioner import Advisor, AdvisorConfig, Layout, SortSpec, TableProfile, Workload, bench
from auto_iceberg_partitioner.advisor import CHANGE
from auto_iceberg_partitioner.replay import replay
from auto_iceberg_partitioner.rowgroups import read_row_groups, whole_files

N = 160_000
ROWS_PER_FILE = 4_000
ROWS_PER_RG = 500


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    start = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
    secs = np.sort(rng.integers(0, 90 * 86_400, N))
    return pa.table({
        "ts": pa.array([start + dt.timedelta(seconds=int(x)) for x in secs], pa.timestamp("us", tz="UTC")),
        "customer_id": pa.array(rng.integers(0, 50_000, N), pa.int64()),
        "sku": pa.array([f"S{x:07d}" for x in rng.integers(0, 10**6, N)]),
        "amount": pa.array(np.round(rng.gamma(2.0, 30.0, N), 2)),
    })


SQL = [
    "SELECT sum(amount) FROM t WHERE customer_id BETWEEN 1000 AND 1600",
    "SELECT count(*) FROM t WHERE customer_id = 42000",
    "SELECT count(*) FROM t WHERE customer_id IN (5, 25000, 49000)",
    "SELECT count(*) FROM t WHERE sku LIKE 'S00012%'",
    "SELECT count(*) FROM t WHERE ts >= TIMESTAMP '2026-02-01 00:00:00+00:00' "
    "AND ts < TIMESTAMP '2026-02-03 00:00:00+00:00'",
]


def write(catalog, data, layout, name):
    return bench.write_table(catalog, f"bench.{name}", [data], layout, rows_per_file=ROWS_PER_FILE,
                             rows_per_row_group=ROWS_PER_RG)


def weighted(wl, fractions):
    w = np.array([s.weight for s in wl.scans])
    return float((w * (1 - np.asarray(fractions))).sum() / w.sum())


@pytest.mark.parametrize("layout", [None, Layout((), SortSpec(("customer_id",))),
                                    Layout((), SortSpec(("sku", "customer_id")))],
                         ids=["ingestion order", "sort customer_id", "sort sku, customer_id"])
def test_footer_replay_matches_pyarrow_row_group_filter(catalog, data, layout):
    t = write(catalog, data, layout, "rg_footers")
    prof = TableProfile.from_table(t)
    rg = read_row_groups(t, prof.tasks, prof.files, prof.columns)
    assert rg.read_files == prof.num_files
    assert rg.mean_per_file == pytest.approx(ROWS_PER_FILE / ROWS_PER_RG, rel=0.15)
    assert rg.stats.bytes.sum() == pytest.approx(prof.files.total_bytes)
    wl = Workload.from_sql(SQL, "t", t.schema(), dialect="duckdb")
    file_level = replay(wl, prof.files, np.ones(len(wl)))
    prof.files.row_groups = rg
    ours = replay(wl, prof.files, np.ones(len(wl)))
    truth = bench.measure_row_groups(t, wl)
    np.testing.assert_allclose(ours.bytes_fraction, truth.bytes_fraction, atol=1e-9)
    np.testing.assert_array_equal(ours.files_read, file_level.files_read)  # footers still opened
    assert (ours.bytes_fraction <= file_level.bytes_fraction + 1e-12).all()


def test_whole_files_equal_file_level(catalog, data):
    t = write(catalog, data, Layout((), SortSpec(("customer_id",))), "rg_whole")
    prof = TableProfile.from_table(t)
    wl = Workload.from_sql(SQL, "t", t.schema(), dialect="duckdb")
    a = replay(wl, prof.files, np.ones(len(wl)))
    prof.files.row_groups = whole_files(prof.files)
    b = replay(wl, prof.files, np.ones(len(wl)))
    np.testing.assert_allclose(a.bytes_fraction, b.bytes_fraction)


def test_row_group_aware_advisor_predicts_physical_row_groups(catalog, data):
    """With row groups on, the baseline (time-ordered files) already skips row groups for
    the ts filter; the advisor's predicted skipping for the recommended sort matches the
    row groups pyarrow keeps once the table is rewritten."""
    base = write(catalog, data, None, "rg_base")
    prof = TableProfile.from_table(base)
    cfg = AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()), row_group_pruning=True)
    rec = Advisor(base, SQL, table_name="t", dialect="duckdb", now_ms=0, config=cfg).recommend()
    assert rec.action == CHANGE, rec.explain()
    assert any(n.startswith("row-group pruning:") for n in rec.notes), rec.explain()
    wl = Workload.from_sql(SQL, "t", base.schema(), dialect="duckdb")
    assert rec.baseline.bytes_skipped == pytest.approx(
        weighted(wl, bench.measure_row_groups(base, wl).bytes_fraction), abs=1e-9)

    phys = write(catalog, data, rec.layout, "rg_rec")
    wl2 = Workload.from_sql(SQL, "t", phys.schema(), dialect="duckdb")
    got_rg = weighted(wl2, bench.measure_row_groups(phys, wl2).bytes_fraction)
    got_files = weighted(wl2, bench.measure_pruning(phys, wl2).bytes_fraction)
    assert rec.best.replay.bytes_skipped == pytest.approx(got_rg, abs=0.03), rec.explain()
    assert got_rg > got_files + 0.02  # row groups add skipping the file level misses


def test_row_groups_change_the_benefit_not_the_file_count(catalog, data):
    base = write(catalog, data, None, "rg_cmp")
    prof = TableProfile.from_table(base)
    kw = dict(file_bytes=prof.full_file_bytes(prof.rows_per_file()))
    off = Advisor(base, SQL, table_name="t", dialect="duckdb", now_ms=0,
                  config=AdvisorConfig.scaled_to(kw["file_bytes"])).recommend()
    on = Advisor(base, SQL, table_name="t", dialect="duckdb", now_ms=0,
                 config=AdvisorConfig.scaled_to(kw["file_bytes"], row_group_pruning=True)).recommend()
    assert on.baseline.bytes_skipped > off.baseline.bytes_skipped
    np.testing.assert_array_equal(on.baseline.files_read, off.baseline.files_read)


@pytest.mark.parametrize("layout", [None, Layout((), SortSpec(("customer_id",)))], ids=["ingestion", "sorted"])
def test_row_group_counts_match_duckdb(tmp_path, data, layout):
    """DuckDB's own Parquet reader over iceberg_scan: the row groups it scans are the ones
    the footer model keeps."""
    pytest.importorskip("duckdb")
    from auto_iceberg_partitioner.engines.duckdb import DuckDBEngine
    from auto_iceberg_partitioner.predicates import file_mask

    with DuckDBEngine(str(tmp_path)) as eng:
        try:
            import duckdb

            duckdb.connect().execute("INSTALL iceberg; LOAD iceberg")
        except Exception as e:  # offline: no extension
            pytest.skip(f"duckdb iceberg extension unavailable: {e}")
        t = bench.write_table(eng.catalog, eng.qualified("t"), [data], layout, rows_per_file=ROWS_PER_FILE,
                              rows_per_row_group=ROWS_PER_RG)
        prof = TableProfile.from_table(t)
        rg = read_row_groups(t, prof.tasks, prof.files, prof.columns)
        wl = Workload.from_sql(SQL, "t", t.schema(), dialect="duckdb")
        for sql, scan in zip(SQL, wl.scans):
            got, _ = eng.row_groups_scanned(sql, "t")
            ours = int((file_mask(scan.predicates, rg.stats) & file_mask(scan.predicates, prof.files)[rg.parent]).sum())
            assert got == ours, sql
