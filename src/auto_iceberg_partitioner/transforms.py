"""Iceberg partition transforms applied to encoded value arrays (for layout simulation)."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import numpy as np
from pyiceberg import types as T
from pyiceberg.transforms import BucketTransform

from . import values as V
from .model import parse_transform

_US_PER_DAY = 86_400_000_000
_US_PER_HOUR = 3_600_000_000


@lru_cache(maxsize=256)
def _bucket_fn(n: int, t: T.IcebergType):
    return BucketTransform(n).transform(t)


def bucket_ids(values: Iterable, n: int, t: T.IcebergType) -> np.ndarray:
    """Iceberg's murmur3 bucket id for each domain value (-1 for nulls)."""
    fn = _bucket_fn(n, t)
    out = []
    for v in values:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out.append(-1)
        else:
            out.append(int(fn(V.raw_value(v, t))))
    return np.array(out, dtype=np.int64)


def _days(arr: np.ndarray, t: T.IcebergType) -> np.ndarray:
    if V.is_timestamp(t):
        return np.floor(arr / _US_PER_DAY)
    return arr


def _calendar(arr: np.ndarray, t: T.IcebergType, unit: str) -> np.ndarray:
    days = _days(arr, t)
    out = np.full(len(days), np.nan)
    ok = ~np.isnan(days)
    d = days[ok].astype("int64").astype("datetime64[D]")
    out[ok] = d.astype(f"datetime64[{unit}]").astype(np.int64)
    return out


def apply_transform(transform: str, arr: np.ndarray, t: T.IcebergType) -> np.ndarray:
    """Apply an Iceberg transform (string form) to an encoded array; nulls stay null."""
    name, param = parse_transform(transform)
    if name == "identity":
        return arr
    if name == "day":
        return _days(arr, t)
    if name == "hour":
        if not V.is_timestamp(t):
            raise ValueError("hour transform needs a timestamp column")
        return np.floor(arr / _US_PER_HOUR)
    if name == "month":
        return _calendar(arr, t, "M")
    if name == "year":
        return _calendar(arr, t, "Y")
    if name == "bucket":
        codes, uniq = V.factorize(arr)
        ids = np.append(bucket_ids(uniq, param, t), -1)  # trailing slot for the null code
        return ids[codes].astype(np.float64)
    if name == "truncate":
        if V.is_string_array(arr):
            return np.array([None if s is None else s[:param] for s in arr], dtype=object)
        if isinstance(t, T.DecimalType):  # Iceberg truncates the *unscaled* decimal value
            scale = 10.0**t.scale
            unscaled = np.round(arr * scale)
            return (unscaled - np.mod(unscaled, param)) / scale
        return arr - np.mod(arr, param)
    raise ValueError(f"unsupported transform {transform!r}")


def transform_supports(transform: str, t: T.IcebergType) -> bool:
    name, _ = parse_transform(transform)
    if name in ("year", "month", "day"):
        return V.is_temporal(t)
    if name == "hour":
        return V.is_timestamp(t)
    if name == "bucket":
        return isinstance(t, (T.IntegerType, T.LongType, T.DateType, T.TimestampType,
                              T.TimestamptzType, T.StringType, T.DecimalType, T.UUIDType, T.TimeType))
    if name == "truncate":
        return isinstance(t, (T.IntegerType, T.LongType, T.StringType, T.DecimalType))
    return True


def transform_prunes(transform: str, ops: Iterable[str]) -> bool:
    """Whether partitioning by ``transform`` can prune a scan with predicates ``ops``."""
    ops = set(ops)
    name, _ = parse_transform(transform)
    if name == "bucket":
        return bool(ops & {"eq", "in"})
    if name in ("year", "month", "day", "hour"):
        return bool(ops - {"starts_with", "not_null"})
    return bool(ops - {"not_null"})
