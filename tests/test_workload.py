import datetime as dt

import pytest
from pyiceberg import types as T

from auto_iceberg_partitioner import Predicate, Workload

COLS = {
    "ts": T.TimestampType(),
    "d": T.DateType(),
    "id": T.LongType(),
    "price": T.DecimalType(10, 2),
    "region": T.StringType(),
    "name": T.StringType(),
}


def days(s: str) -> float:
    return float((dt.date.fromisoformat(s) - dt.date(1970, 1, 1)).days)


def preds(sql: str, table: str = "t", dialect: str | None = None) -> list[set[str]]:
    w = Workload.from_sql([sql], table, COLS, dialect=dialect)
    return [{str(p) for p in s.predicates} for s in w.scans]


def test_comparisons_flip_and_cast():
    (got,) = preds("SELECT * FROM t WHERE 5 < id AND d >= DATE '2024-01-01' AND price <= 10")
    assert got == {"id > 5.0", f"d >= {days('2024-01-01')}", "price <= 10.0"}


def test_interval_arithmetic_and_between():
    (got,) = preds(
        "SELECT id FROM t WHERE d BETWEEN DATE '2024-01-31' AND DATE '2024-01-31' + INTERVAL '1' MONTH"
    )
    assert got == {f"d between {days('2024-01-31')} and {days('2024-02-29')}"}


def test_timestamp_literal():
    (got,) = preds("SELECT * FROM t WHERE ts >= TIMESTAMP '2024-01-01 00:00:01'")
    (p,) = got
    assert p == f"ts >= {float((dt.datetime(2024, 1, 1, 0, 0, 1) - dt.datetime(1970, 1, 1)) // dt.timedelta(microseconds=1))}"


def test_in_like_null():
    (got,) = preds(
        "SELECT * FROM t WHERE region IN ('EU', 'US') AND name LIKE 'abc%' AND id IS NOT NULL AND price IS NULL"
    )
    assert got == {"region in ['EU', 'US']", "name starts_with 'abc'", "id not null", "price is null"}


def test_like_without_wildcard_is_equality():
    (got,) = preds("SELECT * FROM t WHERE name LIKE 'abc'")
    assert got == {"name = 'abc'"}


def test_or_same_column_becomes_in():
    (got,) = preds("SELECT * FROM t WHERE region = 'EU' OR region = 'US'")
    assert got == {"region in ['EU', 'US']"}


def test_or_envelope_across_branches():
    (got,) = preds(
        "SELECT * FROM t WHERE (region = 'EU' AND id BETWEEN 1 AND 5) OR (region = 'US' AND id BETWEEN 10 AND 20)"
    )
    assert got == {"region in ['EU', 'US']", "id between 1.0 and 20.0"}


def test_or_on_different_columns_is_dropped():
    (got,) = preds("SELECT * FROM t WHERE region = 'EU' OR id = 3")
    assert got == set()


def test_unusable_predicates_are_dropped():
    (got,) = preds(
        "SELECT * FROM t WHERE id <> 3 AND NOT (region = 'x') AND id = price AND id IN (SELECT id FROM u)"
    )
    assert got == set()


def test_alias_and_join_ownership():
    sql = """
        SELECT * FROM t AS a JOIN u AS b ON a.id = b.id AND b.region = 'EU'
        WHERE a.region = 'US' AND b.d > DATE '2020-01-01'
    """
    (got,) = preds(sql)
    assert got == {"region = 'US'"}


def test_subquery_scopes_produce_separate_scans():
    sql = """
        SELECT id FROM t WHERE region = 'EU'
        AND id IN (SELECT id FROM t WHERE region = 'US')
    """
    got = preds(sql)
    assert sorted(map(sorted, got)) == [["region = 'EU'"], ["region = 'US'"]]


def test_projection_and_star():
    w = Workload.from_sql(["SELECT id, region FROM t WHERE d > DATE '2020-01-01'"], "t", COLS)
    assert w.scans[0].projected_columns == {"id", "region", "d"}
    w = Workload.from_sql(["SELECT * FROM t"], "t", COLS)
    assert w.scans[0].projected_columns == set(COLS)


def test_table_matching_with_schema_prefix():
    w = Workload.from_sql(["SELECT * FROM db.t WHERE id = 1", "SELECT * FROM other.t2 WHERE id = 1"], "db.t", COLS)
    assert len(w) == 1


def test_weights_signature_and_frequency():
    w = Workload.from_sql(
        [("SELECT * FROM t WHERE id = 1", 3.0), ("SELECT * FROM t WHERE id = 2", 1.0), "SELECT * FROM t"],
        "t",
        COLS,
    )
    assert w.total_weight == 5.0
    assert w.scans[0].signature == w.scans[1].signature  # literal-insensitive
    assert w.column_frequency() == {"id": pytest.approx(0.8)}


def test_unknown_columns_are_dropped_with_schema():
    (got,) = preds("SELECT * FROM t WHERE nope = 1 AND id = 2")
    assert got == {"id = 2.0"}


def test_predicate_validation():
    with pytest.raises(ValueError):
        Predicate("a", "bogus", (1,))
