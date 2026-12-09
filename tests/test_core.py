"""Unit tests for values, transforms, predicates, simulation and policy (no DuckDB needed)."""

import datetime as dt
from decimal import Decimal

import numpy as np
import pyarrow as pa
import pytest
from pyiceberg import types as T

from auto_iceberg_partitioner import AdvisorConfig, Layout, PartitionFieldSpec, Predicate, SortSpec
from auto_iceberg_partitioner import values as V
from auto_iceberg_partitioner.candidates import combined_selectivity
from auto_iceberg_partitioner.metadata import FileSet
from auto_iceberg_partitioner.policy import CostModel, required_benefit, write_intensity
from auto_iceberg_partitioner.predicates import file_mask, row_mask
from auto_iceberg_partitioner.simulate import Sample, layout_order, simulate_layout, zorder_key
from auto_iceberg_partitioner.state import FeedbackStore
from auto_iceberg_partitioner.transforms import apply_transform, bucket_ids


def test_encode_array_types_and_nulls():
    d = V.encode_array(pa.array([dt.date(1970, 1, 2), None]), T.DateType())
    assert d[0] == 1 and np.isnan(d[1])
    ts = V.encode_array(pa.array([dt.datetime(1970, 1, 1, 0, 0, 1)], pa.timestamp("ms")), T.TimestampType())
    assert ts[0] == 1_000_000
    dec = V.encode_array(pa.array([Decimal("1.25")], pa.decimal128(5, 2)), T.DecimalType(5, 2))
    assert dec[0] == 1.25
    s = V.encode_array(pa.array(["b", None, "a"]), T.StringType())
    assert list(V.null_mask(s)) == [False, True, False]
    codes, uniq = V.factorize(s)
    assert list(codes) == [1, 2, 0] and list(uniq) == ["a", "b"]


def test_literal_round_trip():
    t = T.DecimalType(15, 2)
    assert str(V.to_iceberg_literal(V.encode_literal("24", t), t)) == "24.00"
    assert V.to_iceberg_literal(V.encode_literal("2024-02-29", T.DateType()), T.DateType()) == "2024-02-29"


def test_time_transforms():
    days = V.encode_array(pa.array([dt.date(2024, 1, 31), dt.date(2024, 2, 1), dt.date(2025, 3, 1)]), T.DateType())
    months = apply_transform("month", days, T.DateType())
    assert list(months) == [(2024 - 1970) * 12, (2024 - 1970) * 12 + 1, (2025 - 1970) * 12 + 2]
    years = apply_transform("year", days, T.DateType())
    assert list(years) == [54, 54, 55]
    ts = np.array([3_600_000_000 * 25.5])
    assert apply_transform("day", ts, T.TimestampType())[0] == 1
    assert apply_transform("hour", ts, T.TimestampType())[0] == 25


def test_bucket_matches_iceberg_spec():
    # Iceberg spec test vector: bucket(34L) with 16 buckets -> murmur3 hash 2017239379 -> 3
    assert bucket_ids([34.0], 16, T.LongType())[0] == 3
    out = apply_transform("bucket[16]", np.array([34.0, np.nan]), T.LongType())
    assert out[0] == 3 and out[1] == -1


def test_truncate():
    assert list(apply_transform("truncate[10]", np.array([1.0, 19.0, -1.0]), T.LongType())) == [0, 10, -10]
    # Iceberg spec: decimals truncate the unscaled value, so W=10 on scale 2 means 0.10 steps
    assert list(apply_transform("truncate[10]", np.array([1.29, 12.34]), T.DecimalType(9, 2))) == [1.2, 12.3]
    s = np.array(["abcdef", None], dtype=object)
    assert list(apply_transform("truncate[3]", s, T.StringType())) == ["abc", None]


def _files():
    fs = FileSet(rows=np.array([10.0, 10.0, 10.0]), bytes=np.array([1.0, 1.0, 1.0]),
                 types={"x": T.LongType(), "s": T.StringType()})
    fs.lo["x"], fs.hi["x"] = np.array([0.0, 10.0, -np.inf]), np.array([9.0, 19.0, np.inf])
    fs.nulls["x"] = np.array([0, 10, -1])
    fs.lo["s"] = np.array(["a", "m", V.STR_MIN], dtype=object)
    fs.hi["s"] = np.array(["l", "z", V.STR_MAX], dtype=object)
    fs.nulls["s"] = np.array([0, 0, 0])
    return fs


@pytest.mark.parametrize(
    "pred, expected",
    [
        (Predicate("x", "eq", (5.0,)), [True, False, True]),  # file 2 is all-null
        (Predicate("x", "gt", (9.0,)), [False, False, True]),
        (Predicate("x", "in", (12.0, 3.0)), [True, False, True]),
        (Predicate("x", "is_null"), [False, True, True]),  # unknown null count may hold nulls
        (Predicate("x", "not_null"), [True, False, True]),
        (Predicate("s", "starts_with", ("n",)), [False, True, True]),
        (Predicate("s", "lt", ("b",)), [True, False, True]),
        (Predicate("unknown", "eq", (1.0,)), [True, True, True]),
    ],
)
def test_file_mask(pred, expected):
    assert list(file_mask([pred], _files())) == expected


def test_row_mask_strings_and_nulls():
    arr = np.array(["abc", None, "abd", "x"], dtype=object)
    assert list(row_mask(Predicate("s", "starts_with", ("ab",)), arr)) == [True, False, True, False]
    assert list(row_mask(Predicate("s", "in", ("x", "abc")), arr)) == [True, False, False, True]
    num = np.array([1.0, np.nan, 3.0])
    assert list(row_mask(Predicate("n", "le", (2.0,)), num)) == [True, False, False]
    assert list(row_mask(Predicate("n", "is_null"), num)) == [False, True, False]


def test_zorder_key_interleaves():
    a = np.array([0, 1, 0, 1])
    b = np.array([0, 0, 1, 1])
    z = zorder_key([a, b])
    assert list(np.argsort(z)) == [0, 2, 1, 3]  # a's bit is the more significant one


def test_layout_order_groups_partitions_then_sorts():
    cols = {"p": np.array([2.0, 1.0, 2.0, 1.0]), "s": np.array([4.0, 3.0, 1.0, 2.0])}
    types = {"p": T.LongType(), "s": T.LongType()}
    order, gid, _ = layout_order(Layout((PartitionFieldSpec("p"),), SortSpec(("s",))), cols, types)
    assert list(cols["p"][order]) == [1, 1, 2, 2]
    assert list(cols["s"][order]) == [2, 3, 1, 4]
    assert list(gid) == [0, 0, 1, 1]


def test_simulate_layout_shadow_files():
    n = 1000
    rng = np.random.default_rng(0)
    x = rng.permutation(n).astype(float)
    sample = Sample.from_arrays({"x": x}, fraction=0.5)  # sample is half the table
    files, info = simulate_layout(sample, Layout(sort=SortSpec(("x",))), {"x": T.LongType()},
                                  rows_per_file=200, bytes_per_row=10)
    assert info.shadow_files == 10 and info.sample_rows_per_file == 100
    assert files.total_rows == 2000  # scaled back to table rows
    assert list(files.lo["x"][:2]) == [0, 100] and list(files.hi["x"][:2]) == [99, 199]
    # a 10% range predicate touches exactly one sorted shadow file
    assert file_mask([Predicate("x", "between", (100.0, 199.0))], files).sum() == 1


def test_combined_selectivity_backoff():
    assert combined_selectivity([0.1]) == pytest.approx(0.1)
    assert combined_selectivity([0.5, 0.1]) == pytest.approx(0.1 * 0.5**0.5)


def test_thresholds():
    cfg = AdvisorConfig()
    assert required_benefit(10, 0, cfg) == pytest.approx(11.0)  # theta margin dominates
    assert required_benefit(10, 5, cfg) == pytest.approx(10 + 2**5 - 1)  # hysteresis dominates
    # far from the best possible benefit -> relative margin relaxes toward 1
    assert required_benefit(10, 0, cfg, b_max=1000) == pytest.approx(10.01)


def test_cost_model_and_write_intensity():
    cfg = AdvisorConfig()
    cm = CostModel.build(bytes_written=50, table_bytes=100, config=cfg)
    assert cm.full_rewrite == 40 and cm.incremental == pytest.approx(10)
    assert cm.rewrite_pays_off(41, cfg) and not cm.rewrite_pays_off(39, cfg)
    assert write_intensity(100, 100, 10) == pytest.approx(0.1)


def test_feedback_store_round_trip(tmp_path):
    path = tmp_path / "fb.json"
    fb = FeedbackStore(path)
    delta = fb.record("u", "k", estimated=10, verified=8.5, num_scans=3)
    assert delta == pytest.approx(-0.5)
    assert fb.record("u", "k", estimated=0, verified=100, num_scans=1) == 1.0  # clamped
    fb.mark_verified("u")
    fb.record_change("u")
    fb.save()
    again = FeedbackStore(path)
    assert again.correction("u", "k") == 1.0 and again.verified_before("u") and again.changes("u") == 1
