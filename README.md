# auto-iceberg-partitioner

**Tell it what queries you run. It tells you how to lay out your Iceberg table, and how much
less data those queries will read, before you rewrite a single file.**

![Measured pruning on physically rewritten Iceberg tables](https://raw.githubusercontent.com/lawrencemq/auto-iceberg-partitioner/main/docs/img/outcomes.png)

## What it does

How an Iceberg table is partitioned and sorted decides how much data every query reads. A
well-laid-out table lets the engine skip most files; a poorly laid-out one reads everything,
however selective the filter. Choosing the layout by hand means guessing, and rewriting a
large table to test a guess is expensive.

This library replaces the guess with a measurement. Give it a table's Iceberg metadata and
the SQL that runs against it, and it:

1. **Recommends a layout**, partition first, with one or two partition fields (such as
   `day(event_ts), channel`). It adds a sort or z-order only when that earns its extra
   compaction cost.
2. **Keeps files healthy.** It rejects partition specs that would leave files under 128 MiB,
   with a small tail of small files tolerated.
3. **Predicts the payoff.** It simulates each candidate on a sample of your data and replays
   your queries against it, so it can say "this will skip 87% of bytes" before you change
   anything.
4. **Knows when to do nothing.** If the gain does not pay for the rewrite, the answer is KEEP.
5. **Writes the DDL** to apply it, for Spark or Trino.

The predictions hold up. On tables rewritten for real and measured with Spark or with
Iceberg's own planner, predicted and actual data skipped agree to within a tenth of a point
on every benchmark scenario. For example, on Spark, partitioning a retail sales table by day cut the data its
queries read to 13% of what they read before, exactly as predicted. See [Outcomes](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/outcomes.md) and
[Engines](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/engines.md).

The method follows **AutoLiquid** (*"AutoLiquid: Autonomic Data Layout Optimization for the
Databricks Lakehouse"*, PVLDB 19, 2026), adapted from Delta Liquid Clustering to Iceberg
partition specs and sort orders.

## Installation

```bash
pip install auto-iceberg-partitioner            # or: uv add auto-iceberg-partitioner
pip install 'auto-iceberg-partitioner[spark]'   # + PySpark engine (needs Java 17+)
pip install 'auto-iceberg-partitioner[bench]'   # + DuckDB harness and synthetic data generator
pip install 'auto-iceberg-partitioner[trino]'   # + client for an existing Trino server
```

The advisor itself needs only pyiceberg, pyarrow, numpy and sqlglot, and Python 3.11+. It
reads metadata and samples data files; it never writes to your table.

## Quick start

```python
from pyiceberg.catalog import load_catalog
from auto_iceberg_partitioner import Advisor

table = load_catalog("prod").load_table("sales.orders")
queries = [...]   # SQL text, or (sql, weight) pairs such as run counts from your query log

rec = Advisor(table, queries, dialect="spark").recommend()
print(rec.explain())
for stmt in rec.to_sql("spark", "prod.sales.orders"):
    print(stmt)
```

Output, from a TPC-H `orders` table (trimmed):

```
Table orders: 450 files, 49.5 MiB, 1,500,000 rows; current layout: partition by [-] sort by [-]
Workload: 60 scans; filtered columns: o_orderdate (42%), o_orderstatus (8%)
Baseline (replayed on real manifests): ... 0.0% of bytes skipped
Recommendation: CHANGE to partition by [month(o_orderdate)] sort by [-]
  predicted bytes skipped: 36.6%
  kind: partition; ... full rewrite 4 scans -> rewrite existing data now
  partition files: ~80 partitions, ~432 files ...
Rejected partition day(o_orderdate): 100% of bytes would sit in files under ... ; median file 21.0 KiB
ALTER TABLE prod.sales.orders ADD PARTITION FIELD months(o_orderdate);
CALL prod.system.rewrite_data_files(table => 'sales.orders', strategy => 'binpack', options => map('rewrite-all', 'true'));
```

It chose monthly partitions over a sort, because partitioning is cheaper to maintain and
nearly as effective here. It also rejected daily partitions, which would shred the table into
tiny files. After the rewrite, queries skip 36.6% of the data they read today.

**Joins.** If queries filter through dimension tables (`JOIN date_dim ... WHERE d_year = 2026`),
pass those tables so the advisor can follow the join:

```python
from auto_iceberg_partitioner import Dimension

dims = [Dimension.from_iceberg(catalog.load_table("sales.date_dim"))]
rec = Advisor(table, queries, dialect="spark", dimensions=dims).recommend()
```

More options are in [Configuration](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/configuration.md).

## Documentation

The documentation is also published as a website:
[lawrencemq.github.io/auto-iceberg-partitioner](https://lawrencemq.github.io/auto-iceberg-partitioner/).

- [Why](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/why.md) · [How it works](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/how-it-works.md) · [Partition specs](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/partitioning.md) · [Configuration](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/configuration.md)
- [Engines](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/engines.md): Spark (primary), DuckDB and Trino
- [Outcomes](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/outcomes.md) · [Latency and cost](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/latency.md) · [The math](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/math.md) · [Testing](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/testing.md)
- [Design](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/design.md) · [Development](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/development.md) · [Limitations](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/docs/limitations.md)

## License

[Apache License 2.0](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/LICENSE)
