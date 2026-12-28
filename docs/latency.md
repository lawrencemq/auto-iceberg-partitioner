# Latency and cost

The advisor scores layouts in bytes skipped and prices them with constants from the paper.
This page covers three checks on those proxies:
- **Row groups:** skipping inside files.
- **Wall-clock time:** whether skipped bytes turn into faster queries.
- **Calibration:** measuring the cost constants on your engine.

## Row groups: skipping inside files

Iceberg manifests hold one min/max per column per *file*. Parquet footers hold them per *row
group*, and readers skip row groups whose statistics rule a filter out. Spark's Iceberg
reader, DuckDB and Trino all do this. A sort therefore pays twice:
- At planning, files with tight ranges are skipped.
- At read time, row groups with tight ranges are skipped inside the files that are read.

With 512 MiB files and 128 MiB row groups, the second level is about four times finer.

`AdvisorConfig(row_group_pruning=True)` models it:

- **Baseline.** The footers of up to `max_footer_reads` files are read, largest first, one
  ranged read each. Columns are mapped to Iceberg field ids, so renames are safe. Files past
  the limit count at file level.
- **Shadow files.** Each simulated file is cut into row groups of the size the footers show,
  or `rows_per_row_group`, or 128 MiB (Iceberg's default) at the table's bytes per row.
- **Replay.** A scan opens the files that survive planning and reads only their row groups
  that survive the filter. Merge-on-read delete files are read once per file opened.

It is off by default: it reads footers, and the paper's model is file level. The model is
checked against two readers that share no code with it:

| check | what it compares | result |
|---|---|---|
| pyarrow | replay on real footers vs. pyarrow's Parquet statistics filter (`split_by_row_group`) on the files pyiceberg plans, for pyiceberg- and Spark-written files | equal, every query |
| DuckDB | row groups the model keeps vs. `Row Groups Scanned` in DuckDB's `EXPLAIN ANALYZE` over `iceberg_scan` | equal, every query |
| advisor | predicted bytes for the recommended layout vs. pyarrow on the rewritten table | 84.0% vs 84.0% skipped |

(`tests/test_row_groups.py`, `tests/test_spark.py::test_row_groups_of_spark_files`.)

**It can change the answer.** On a time-ordered table queried by customer, SKU and time:
- **File level:** a sort on `customer_id` is predicted to skip 57%, and 56% of bytes are
  skipped at file level. Readers really skip 69% once row groups count.
- **Row groups:** the advisor picks `month(ts), truncate(3, sku)` sorted by `customer_id`,
  which skips 84%. The sort inside each partition pays off in row groups that the file level
  cannot see.

## Wall-clock time

`latency.compare_latency(engine, table, layout, sql)` works in three steps:
1. Time each query on the table as it is (median of several runs, after a warm-up).
2. Copy the table and move the copy to `layout` with the engine's own DDL.
3. Time the queries again and report the speedup next to predicted and measured bytes.

The original table is not changed. `latency.time_queries` times any list of queries.
`SparkEngine` and `DuckDBEngine` implement it; DuckDB times `iceberg_scan` over the table's
own files.

`experiments/latency.py` runs this on local Spark with 3 million time-ordered events
(57 MiB in 55 files, row groups of about an eighth of a file;
[full results](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/experiments/results/latency.md)):

![Latency before and after, and measured cost factors](img/latency.png)

- **At file level the advisor would change nothing.** Its best layout is +0.6 points over
  the baseline, so it keeps the current one.
- **With row groups it recommends `day(ts)` + `zorder(customer_id, sku)`.** Predicted bytes
  skipped rise from 32% to 66%.
- **The workload ran 31% faster.** The filters on time sped up 1.6–1.9×, through
  partitions. Customer and SKU filters sped up 1.3–1.7×, through row groups. Spark's file
  counts show 100% of files still read for those, and the gain is inside the files.
- **Not all of it is skipping.** The full aggregate, which skips nothing, also ran 1.2×
  faster on the rewritten copy, plausibly from its freshly compacted files. Read the
  filtered queries' speedups relative to that.
- **Small and local.** Fixed costs (planning, task launch) are a large share of a 0.1-second
  query. On large tables the time tracks bytes more closely.

## Calibrating the cost factors

The cost model charges a full rewrite `rewrite_multiplier × factor` table scans, with
factors from the paper:

| kind | default |
|---|---:|
| partition | 2 |
| linear sort | 10 |
| z-order | 20 |

`latency.calibrate` measures them on your engine instead:

```python
from auto_iceberg_partitioner import AdvisorConfig, Layout, PartitionFieldSpec, SortSpec
from auto_iceberg_partitioner.engines import SparkEngine
from auto_iceberg_partitioner.latency import calibrate

with SparkEngine(warehouse) as spark:
    cal = calibrate(spark, "events", [
        Layout((PartitionFieldSpec("ts", "month"),)),            # partition
        Layout((), SortSpec(("customer_id",))),                  # linear sort
        Layout((), SortSpec(("customer_id", "ts"), "zorder")),   # z-order
    ], small_files=200)
print(cal.describe())
config = cal.apply(AdvisorConfig())   # the defaults with the measured factors
```

It works on copies (`<table>_calib*`), never the table itself:
- **Full scan.** A copy with the table's file count is read in full.
- **Rewrite cost.** A copy is moved to each layout with the engine's DDL, and
  `factor = rewrite seconds / (rewrite_multiplier × scan seconds)`.
- **File-open cost** (with `small_files`). The extra seconds per extra file, against the time
  to read one full-size file, give `file_open_cost`.

On local Spark the measured rewrites cost 4–6 full scans:

| kind | measured factor | default |
|---|---:|---:|
| partition | 2.4 | 2 |
| sort | 2.2 | 10 |
| z-order | 3.1 | 20 |
| `file_open_cost` | 0 (local disk) | 0.02 |

The defaults are therefore conservative for Spark at this scale. Calibrated costs make
sorts and z-orders easier to justify on tables that are written often. Measure on a
representative copy on your own cluster. A shared cluster gives noisy timings, and object
storage has a real per-file cost that a local disk does not.
