"""A small synthetic retail warehouse for type-, ingestion- and join-diverse tests.

One fact table (``sales``) and three dimensions (``date_dim``, ``customer``, ``item``), built
with numpy so they are deterministic. The fact table covers every Iceberg primitive a
workload commonly filters on: long/int, date, timestamptz, time, decimal, float, double,
boolean, string (low and high cardinality, nullable) and uuid.

Three ingestion modes produce the same rows with different physical histories:

* ``backfill``  -- one append of all rows in random order (a migrated or re-loaded table);
* ``batch``     -- one append per day, rows shuffled within the day (a nightly ETL job);
* ``streaming`` -- rows in arrival order, about 5% arriving up to 3 days late, in many small
  files (a micro-batch sink that has not been compacted).

:func:`workload` returns templated SQL queries, with weights, over the warehouse.
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import numpy as np
import pyarrow as pa

EPOCH = dt.date(1970, 1, 1)
START = dt.date(2026, 1, 1)
CHANNELS = ["store", "web", "app", "phone"]
CHANNEL_P = [0.45, 0.30, 0.20, 0.05]
COUNTRIES = ["US", "GB", "DE", "FR", "JP", "BR", "IN", "CA", "AU", "MX", "ES", "IT"]
SEGMENTS = ["consumer", "smb", "enterprise"]
CATEGORIES = ["grocery", "apparel", "electronics", "home", "toys", "sports", "beauty",
              "books", "garden", "auto"]
PROMOS = ["SPRING10", "SPRING20", "SUMMER15", "VIP5", "WELCOME", "FLASH50", "BUNDLE"]
INGESTION_MODES = ("backfill", "batch", "streaming")
US_PER_DAY = 86_400_000_000


@dataclass
class Warehouse:
    sales: pa.Table
    date_dim: pa.Table
    customer: pa.Table
    item: pa.Table
    arrival_us: np.ndarray  # when each sales row reached the lake (micros since epoch)
    days: int

    @property
    def dimensions(self) -> dict[str, pa.Table]:
        return {"date_dim": self.date_dim, "customer": self.customer, "item": self.item}

    def duckdb(self, con: Any | None = None, sales: pa.Table | None = None):
        """A DuckDB connection with all four tables registered (``sales`` may be replaced)."""
        if con is None:
            import duckdb

            con = duckdb.connect()
        tables = {"sales": self.sales if sales is None else sales, **self.dimensions}
        for name, t in tables.items():
            # real tables (not views) so every cursor of the connection can see them
            con.register("_aip_load", t)
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _aip_load")
            con.unregister("_aip_load")
        return con

    def batches(self, mode: str, *, micro_batches: int | None = None, seed: int = 0) -> list[pa.Table]:
        """The appends an ingestion job in ``mode`` would have made, in commit order."""
        rng = np.random.default_rng(seed)
        n = self.sales.num_rows
        if mode == "backfill":
            return [self.sales.take(pa.array(rng.permutation(n)))]
        if mode == "batch":
            day = _days(self.sales.column("event_date"))
            out = []
            for d in np.unique(day):
                idx = np.flatnonzero(day == d)
                out.append(self.sales.take(pa.array(rng.permutation(idx))))
            return out
        if mode == "streaming":
            order = np.argsort(self.arrival_us, kind="stable")
            parts = np.array_split(order, micro_batches or self.days)
            return [self.sales.take(pa.array(p)) for p in parts if len(p)]
        raise ValueError(f"unknown ingestion mode {mode!r}; expected one of {INGESTION_MODES}")


def _days(col: pa.ChunkedArray) -> np.ndarray:
    return col.cast(pa.int32()).to_numpy()


def _uuids(rng: np.random.Generator, n: int) -> pa.ExtensionArray:
    raw = bytearray(rng.bytes(16 * n))
    for i in range(n):  # RFC 4122 version 4 / variant bits
        raw[16 * i + 6] = (raw[16 * i + 6] & 0x0F) | 0x40
        raw[16 * i + 8] = (raw[16 * i + 8] & 0x3F) | 0x80
    storage = pa.FixedSizeBinaryArray.from_buffers(pa.binary(16), n, [None, pa.py_buffer(bytes(raw))])
    return pa.ExtensionArray.from_storage(pa.uuid(), storage)


def _decimal(values: np.ndarray, precision: int, scale: int) -> pa.Array:
    units = np.round(np.asarray(values, dtype=np.float64) * 10**scale).astype(np.int64)
    return pa.array([Decimal(int(u)).scaleb(-scale) for u in units], pa.decimal128(precision, scale))


def generate(rows: int = 200_000, days: int = 60, customers: int = 20_000, items: int = 1_000,
             stores: int = 50, seed: int = 0) -> Warehouse:
    rng = np.random.default_rng(seed)
    start = (START - EPOCH).days

    # ---- date_dim: one row per calendar day; surrogate key 1..days (+ padding year).
    dd = np.arange(start, start + days, dtype=np.int32)
    dates = np.array(dd, dtype="datetime64[D]")
    y = dates.astype("datetime64[Y]").astype(int) + 1970
    m = dates.astype("datetime64[M]").astype(int) % 12 + 1
    dow = ((dd + 3) % 7).astype(np.int32)  # 0 = Monday
    date_dim = pa.table({
        "d_date_sk": pa.array(np.arange(1, days + 1, dtype=np.int32)),
        "d_date": pa.array(dd, pa.int32()).cast(pa.date32()),
        "d_year": pa.array(y.astype(np.int32)),
        "d_moy": pa.array(m.astype(np.int32)),
        "d_dow": pa.array(dow),
        "d_weekend": pa.array(dow >= 5),
        "d_quarter": pa.array([f"{a}Q{(b - 1) // 3 + 1}" for a, b in zip(y, m)]),
    })

    # ---- customer: skewed countries, uuid business key, signup timestamps.
    cp = np.array([0.5 ** (i / 2) for i in range(len(COUNTRIES))])
    country = rng.choice(len(COUNTRIES), customers, p=cp / cp.sum())
    signup = (start - 3 * 365) * US_PER_DAY + rng.integers(0, 3 * 365 * US_PER_DAY, customers)
    customer = pa.table({
        "c_customer_sk": pa.array(np.arange(1, customers + 1, dtype=np.int64)),
        "c_customer_id": _uuids(rng, customers),
        "c_segment": pa.array(np.array(SEGMENTS)[rng.choice(3, customers, p=[0.8, 0.15, 0.05])]),
        "c_country": pa.array(np.array(COUNTRIES)[country]),
        "c_signup_ts": pa.array(signup, pa.timestamp("us", tz="UTC")),
        "c_vip": pa.array(rng.random(customers) < 0.03),
        "c_credit": _decimal(rng.gamma(2.0, 2500.0, customers), 12, 2),
    })

    # ---- item: surrogate keys assigned per category (as a dimension load would).
    cat = np.sort(rng.integers(0, len(CATEGORIES), items))
    item = pa.table({
        "i_item_sk": pa.array(np.arange(1, items + 1, dtype=np.int32)),
        "i_category": pa.array(np.array(CATEGORIES)[cat]),
        "i_brand": pa.array([f"brand_{int(b):03d}" for b in rng.integers(0, 120, items)]),
        "i_price": _decimal(np.round(rng.lognormal(3.0, 0.9, items), 2), 10, 2),
        "i_weight": pa.array(rng.gamma(2.0, 0.8, items).astype(np.float32)),
    })

    # ---- sales fact.
    day_off = rng.integers(0, days, rows)
    hour = rng.choice(24, rows, p=_diurnal())
    within = hour * 3_600_000_000 + rng.integers(0, 3_600_000_000, rows)
    event_us = (start + day_off) * US_PER_DAY + within
    order = np.argsort(event_us, kind="stable")  # sale ids increase with time
    event_us, day_off, within = event_us[order], day_off[order], within[order]
    # Customers: power-law skew (a few customers buy a lot).
    cust = np.minimum(customers, (rng.pareto(1.2, rows) * 50).astype(np.int64) + 1)
    cust = rng.permutation(customers)[cust - 1] + 1
    item_sk = rng.integers(1, items + 1, rows).astype(np.int32)
    price = np.array([float(p) for p in item.column("i_price").to_pylist()])[item_sk - 1]
    qty = rng.geometric(0.45, rows).astype(np.int32)
    discount = np.round(rng.beta(1.2, 8.0, rows), 4)
    is_return = rng.random(rows) < 0.04
    amount = np.round(price * qty * (1 - discount) * np.where(is_return, -1, 1), 2)
    promo = np.array(PROMOS, dtype=object)[rng.integers(0, len(PROMOS), rows)]
    promo[rng.random(rows) > 0.15] = None
    # Local wall-clock time of the sale: UTC time shifted by a per-store offset.
    store = rng.integers(1, stores + 1, rows).astype(np.int32)
    offset = ((store.astype(np.int64) % 9) - 4) * 3_600_000_000
    local = (within + offset) % US_PER_DAY
    sales = pa.table({
        "sale_id": pa.array(np.arange(1, rows + 1, dtype=np.int64)),
        "event_ts": pa.array(event_us, pa.timestamp("us", tz="UTC")),
        "event_date": pa.array((start + day_off).astype(np.int32), pa.int32()).cast(pa.date32()),
        "sold_date_sk": pa.array((day_off + 1).astype(np.int32)),
        "customer_sk": pa.array(cust.astype(np.int64)),
        "item_sk": pa.array(item_sk),
        "store_id": pa.array(store),
        "channel": pa.array(np.array(CHANNELS)[rng.choice(4, rows, p=CHANNEL_P)]),
        "quantity": pa.array(qty),
        "amount": _decimal(amount, 12, 2),
        "discount": pa.array(discount),
        "weight": pa.array((qty * rng.gamma(2.0, 0.8, rows)).astype(np.float32)),
        "is_return": pa.array(is_return),
        "session_id": _uuids(rng, rows),
        "promo_code": pa.array(promo, pa.string()),
        "local_time": pa.array(local, pa.time64("us")),
    })
    # Arrival: a few seconds to minutes after the event; ~5% are up to 3 days late.
    delay = rng.exponential(120e6, rows)
    late = rng.random(rows) < 0.05
    delay[late] = rng.uniform(0, 3 * US_PER_DAY, late.sum())
    arrival = event_us + delay.astype(np.int64)
    return Warehouse(sales, date_dim, customer, item, arrival, days)


def _diurnal() -> np.ndarray:
    h = np.arange(24)
    w = 0.3 + np.exp(-((h - 13) ** 2) / 18.0) + 0.6 * np.exp(-((h - 20) ** 2) / 6.0)
    return w / w.sum()


# --------------------------------------------------------------------------- workload


def _ts(day: int, hour: int = 0) -> str:
    d = START + dt.timedelta(days=day)
    return f"TIMESTAMPTZ '{d.isoformat()} {hour:02d}:00:00+00'"


def _date(day: int) -> str:
    return f"DATE '{(START + dt.timedelta(days=day)).isoformat()}'"


def workload(wh: Warehouse, *, variants: int = 3, seed: int = 0,
             include: tuple[str, ...] | None = None) -> list[tuple[str, float]]:
    """Templated queries over the warehouse as ``(sql, weight)`` pairs."""
    return [(q, w) for _, q, w in templated(wh, variants=variants, seed=seed, include=include)]


def templated(wh: Warehouse, *, variants: int = 3, seed: int = 0,
              include: tuple[str, ...] | None = None) -> list[tuple[str, str, float]]:
    """``(template, sql, weight)`` triples; see :func:`workload`.

    Weights are runs per 30-day window: dashboards over recent data run hourly or daily;
    investigations (uuid lookups, promo audits) run a few times.
    """
    rng = random.Random(seed)
    sessions = wh.sales.column("session_id").to_pylist()
    days = wh.days
    T: dict[str, tuple[float, Any]] = {
        # Recent-window dashboards: timestamptz and date ranges.
        "recent_revenue": (720, lambda: (
            "SELECT channel, sum(amount) FROM sales WHERE event_ts >= "
            f"{_ts(d := rng.randrange(days - 2), rng.randrange(24))} AND event_ts < {_ts(d + 1)} "
            "GROUP BY channel")),
        "daily_channel": (30, lambda: (
            "SELECT count(*), sum(quantity) FROM sales WHERE event_date BETWEEN "
            f"{_date(d := rng.randrange(days - 7))} AND {_date(d + 6)} "
            f"AND channel = '{rng.choice(CHANNELS[:3])}'")),
        # Star joins: filters live on the dimension (dynamic/semi-join filters).
        "date_join": (30, lambda: (
            "SELECT d.d_dow, sum(s.amount) FROM sales s JOIN date_dim d "
            "ON s.sold_date_sk = d.d_date_sk "
            f"WHERE d.d_moy = {rng.choice(sorted(set(wh.date_dim.column('d_moy').to_pylist())))} "
            f"AND d.d_weekend = {rng.choice(['true', 'false'])} GROUP BY d.d_dow")),
        "item_join": (30, lambda: (
            "SELECT i.i_brand, sum(s.quantity) FROM sales s JOIN item i ON s.item_sk = i.i_item_sk "
            f"WHERE i.i_category = '{rng.choice(CATEGORIES)}' GROUP BY i.i_brand")),
        "vip_semijoin": (4, lambda: (
            "SELECT count(*) FROM sales WHERE customer_sk IN (SELECT c_customer_sk FROM customer "
            f"WHERE c_vip AND c_country = '{rng.choice(COUNTRIES[:4])}')")),
        # Point lookups and investigations.
        "session_lookup": (8, lambda: (
            f"SELECT * FROM sales WHERE session_id = '{rng.choice(sessions)}'")),
        "store_day": (10, lambda: (
            f"SELECT sum(amount) FROM sales WHERE store_id = {rng.randrange(1, 51)} "
            f"AND event_date = {_date(rng.randrange(days))}")),
        "promo_prefix": (4, lambda: (
            f"SELECT promo_code, count(*) FROM sales WHERE promo_code LIKE '{rng.choice(['SPRING', 'SUMMER', 'FLASH'])}%' "
            "GROUP BY promo_code")),
        "promo_present": (2, lambda: "SELECT count(*) FROM sales WHERE promo_code IS NOT NULL"),
        # Numeric ranges of every flavour.
        "big_tickets": (6, lambda: (
            f"SELECT count(*) FROM sales WHERE amount >= {rng.choice([500, 750, 1000])}.00")),
        "heavy_parcels": (3, lambda: (
            f"SELECT count(*) FROM sales WHERE weight > {rng.choice([8.0, 10.0, 12.0])}")),
        "deep_discounts": (3, lambda: (
            f"SELECT count(*) FROM sales WHERE discount BETWEEN {rng.choice([0.4, 0.5])} AND 0.95")),
        "lunch_rush": (5, lambda: (
            f"SELECT store_id, count(*) FROM sales WHERE local_time BETWEEN TIME '{(h := rng.randrange(11, 14)):02d}:00:00' "
            f"AND TIME '{h:02d}:59:59' GROUP BY store_id")),
        "returns": (4, lambda: (
            f"SELECT sum(amount) FROM sales WHERE is_return = true AND event_date >= {_date(rng.randrange(days - 14))}")),
        "big_orders": (3, lambda: f"SELECT count(*) FROM sales WHERE quantity >= {rng.choice([6, 8])}"),
    }
    names = include or tuple(T)
    out: list[tuple[str, str, float]] = []
    for name in names:
        weight, make = T[name]
        for _ in range(variants):
            out.append((name, make(), weight / variants))
    return out


def dimension_objects(wh: Warehouse):
    """The warehouse's dimensions as :class:`~auto_iceberg_partitioner.Dimension` objects."""
    from .joins import Dimension

    return [Dimension.from_arrow(name, t) for name, t in wh.dimensions.items()]
