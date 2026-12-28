"""One comparable value domain per column.

Every value the library compares (manifest bounds, SQL literals, sampled data) is
mapped into the same domain for its column:

* numeric kind (ints, floats, decimals, booleans, dates, times, timestamps) -> ``float``
  (dates as days since epoch, times/timestamps as microseconds), nulls as ``NaN``;
* string kind (strings, UUIDs) -> ``str``, nulls as ``None``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal
from typing import Any

import numpy as np
import pyarrow as pa
from pyiceberg import types as T

NUMERIC = "numeric"
STRING = "string"
UNSUPPORTED = "unsupported"

# Sentinels for unknown string bounds (lowest / highest possible string).
STR_MIN = ""
STR_MAX = "\U0010ffff" * 8

_EPOCH_DATE = dt.date(1970, 1, 1)
_EPOCH_DT = dt.datetime(1970, 1, 1)
_EPOCH_DT_UTC = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
_US = dt.timedelta(microseconds=1)

_NUMERIC_TYPES: tuple[type, ...] = (
    T.IntegerType,
    T.LongType,
    T.FloatType,
    T.DoubleType,
    T.DecimalType,
    T.DateType,
    T.TimeType,
    T.TimestampType,
    T.TimestamptzType,
    T.BooleanType,
)
_INTEGRAL_TYPES: tuple[type, ...] = (
    T.IntegerType,
    T.LongType,
    T.DateType,
    T.TimeType,
    T.TimestampType,
    T.TimestamptzType,
    T.BooleanType,
)


def kind_of(t: T.IcebergType) -> str:
    if isinstance(t, _NUMERIC_TYPES):
        return NUMERIC
    if isinstance(t, (T.StringType, T.UUIDType)):
        return STRING
    return UNSUPPORTED


def leaf_fields(fields) -> list[tuple[str, Any]]:
    """Primitive fields of a schema or struct, struct children included, by lower-case dotted
    path (``payload.user_id``). List and map elements are left out: Iceberg cannot partition
    on them, and engines rarely prune them."""
    out: list[tuple[str, Any]] = []

    def walk(prefix: str, fs) -> None:
        for f in fs:
            name = f"{prefix}{f.name.lower()}"
            if isinstance(f.field_type, T.StructType):
                walk(name + ".", f.field_type.fields)
            else:
                out.append((name, f))

    walk("", fields)
    return out


def is_integral(t: T.IcebergType) -> bool:
    return isinstance(t, _INTEGRAL_TYPES)


def is_temporal(t: T.IcebergType) -> bool:
    return isinstance(t, (T.DateType, T.TimestampType, T.TimestamptzType))


def is_timestamp(t: T.IcebergType) -> bool:
    return isinstance(t, (T.TimestampType, T.TimestamptzType))


# --------------------------------------------------------------------------- scalars


def _micros(d: dt.datetime) -> int:
    if d.tzinfo is not None:
        return (d - _EPOCH_DT_UTC) // _US
    return (d - _EPOCH_DT) // _US


def parse_datetime(s: str) -> dt.datetime:
    s = s.strip().replace(" ", "T", 1)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return dt.datetime.fromisoformat(s)


def encode_bound(value: Any, t: T.IcebergType) -> float | str | None:
    """Encode a value decoded from manifest bounds (``pyiceberg.conversions.from_bytes``)."""
    if value is None:
        return None
    k = kind_of(t)
    if k == NUMERIC:
        return float(value)  # dates/times/timestamps already decode to ints
    if isinstance(t, T.UUIDType):
        return uuid_str(value)
    if k == STRING:
        return str(value)
    return None


def uuid_str(value: Any) -> str:
    """Canonical lowercase UUID text; its lexicographic order equals Iceberg's byte order."""
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return str(uuid.UUID(bytes=bytes(value)))
    return str(uuid.UUID(str(value)))


def encode_literal(value: Any, t: T.IcebergType) -> float | str | None:
    """Encode a python literal (from SQL) for comparison against column ``t``."""
    if value is None:
        return None
    if isinstance(t, T.DateType):
        if isinstance(value, dt.datetime):
            value = value.date()
        if isinstance(value, dt.date):
            return float((value - _EPOCH_DATE).days)
        if isinstance(value, str):
            return float((dt.date.fromisoformat(value.strip()[:10]) - _EPOCH_DATE).days)
        return float(value)
    if is_timestamp(t):
        if isinstance(value, str):
            value = parse_datetime(value)
        if isinstance(value, dt.datetime):
            return float(_micros(value))
        if isinstance(value, dt.date):
            return float(_micros(dt.datetime.combine(value, dt.time())))
        return float(value)
    if isinstance(t, T.TimeType):
        if isinstance(value, str):
            value = dt.time.fromisoformat(value.strip())
        if isinstance(value, dt.time):
            return float(
                ((value.hour * 60 + value.minute) * 60 + value.second) * 1_000_000 + value.microsecond
            )
        return float(value)
    if isinstance(t, T.UUIDType):
        return uuid_str(value)
    k = kind_of(t)
    if k == NUMERIC:
        if isinstance(value, (dt.date, dt.datetime)):
            raise TypeError(f"temporal literal for numeric column: {value!r}")
        if isinstance(value, str) and isinstance(t, T.BooleanType):
            return float(value.strip().lower() in ("true", "t", "1"))
        return float(value)
    if k == STRING:
        return str(value)
    raise TypeError(f"unsupported column type {t}")


def to_iceberg_literal(v: float | str, t: T.IcebergType) -> Any:
    """Inverse of :func:`encode_literal`, producing values pyiceberg expressions accept."""
    if isinstance(t, T.DateType):
        return (_EPOCH_DATE + dt.timedelta(days=int(v))).isoformat()
    if is_timestamp(t):
        d = _EPOCH_DT + dt.timedelta(microseconds=int(v))
        s = d.isoformat()
        return s + "+00:00" if isinstance(t, T.TimestamptzType) else s
    if isinstance(t, T.TimeType):
        return int(v)
    if isinstance(t, T.DecimalType):
        return to_decimal(v, t)
    if isinstance(t, (T.IntegerType, T.LongType)):
        return int(v)
    if isinstance(t, T.BooleanType):
        return bool(v)
    if isinstance(t, (T.FloatType, T.DoubleType)):
        return float(v)
    return str(v)


def to_decimal(v: float, t: T.DecimalType) -> Decimal:
    return Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-t.scale))


def raw_value(v: float | str, t: T.IcebergType) -> Any:
    """Domain value -> the python value Iceberg transforms (bucket/truncate) expect."""
    if isinstance(t, T.UUIDType):
        return uuid.UUID(str(v))
    if kind_of(t) == STRING:
        return str(v)
    if isinstance(t, T.DecimalType):
        return to_decimal(v, t)
    if is_integral(t):
        return int(v)
    return float(v)


# --------------------------------------------------------------------------- arrays


def encode_array(arr: pa.Array | pa.ChunkedArray, t: T.IcebergType) -> np.ndarray:
    """Encode an Arrow column into the column's domain (float64 w/ NaN, or object w/ None)."""
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    k = kind_of(t)
    if k == NUMERIC:
        typ = arr.type
        if pa.types.is_date64(typ):
            arr = arr.cast(pa.date32())
            typ = arr.type
        if pa.types.is_date32(typ):
            arr = arr.cast(pa.int32())
        elif pa.types.is_timestamp(typ):
            arr = arr.cast(pa.timestamp("us", tz=typ.tz)).cast(pa.int64())
        elif pa.types.is_time(typ):
            arr = arr.cast(pa.time64("us")).cast(pa.int64())
        elif pa.types.is_boolean(typ):
            arr = arr.cast(pa.int8())
        out = arr.cast(pa.float64()).to_numpy(zero_copy_only=False)
        return np.asarray(out, dtype=np.float64)
    if k == STRING:
        vals = arr.to_pylist()
        if isinstance(t, T.UUIDType):
            vals = [None if x is None else uuid_str(x) for x in vals]
        return np.array(vals, dtype=object)
    raise TypeError(f"unsupported column type {t}")


def is_string_array(arr: np.ndarray) -> bool:
    return arr.dtype == object


def null_mask(arr: np.ndarray) -> np.ndarray:
    if is_string_array(arr):
        return np.asarray(arr == None, dtype=bool)  # noqa: E711 - elementwise on object arrays
    return np.isnan(arr)


def factorize(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dense rank codes (ordered by value) and the sorted uniques. Nulls get code ``len(uniques)``."""
    nulls = null_mask(arr)
    codes = np.empty(len(arr), dtype=np.int64)
    present = arr[~nulls]
    if is_string_array(arr):
        uniq, inv = np.unique(present.astype(str), return_inverse=True)
        uniq = uniq.astype(object)
    else:
        uniq, inv = np.unique(present, return_inverse=True)
    codes[~nulls] = inv
    codes[nulls] = len(uniq)
    return codes, uniq
