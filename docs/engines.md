# Engines

The advisor is engine-neutral: it reads Iceberg metadata and SQL text. Engines
(`auto_iceberg_partitioner.engines`) check it end to end. Each one writes a table in a
layout with its own writer, runs the advisor's DDL, and reports what it actually read.

| engine | role | writer | pruning measured from | join filters prune by |
|---|---|---|---|---|
| `SparkEngine` | **primary** | Spark's Iceberg writer, `rewrite_data_files` | files in each Iceberg scan after Spark's runtime filters | partition values only |
| `DuckDBEngine` | secondary | pyiceberg | pyiceberg's planner | partition values and file min/max |
| `TrinoEngine` | secondary, client only | Trino | physical input bytes | partition values and file min/max |

```python
from auto_iceberg_partitioner import Advisor, AdvisorConfig
from auto_iceberg_partitioner.engines import SparkEngine

with SparkEngine("/tmp/warehouse") as spark:            # local[2], Hadoop catalog
    t = spark.write_table("sales", arrow_table, target_file_bytes=256 * 2**20)
    rec = Advisor(t, queries, table_name="sales", dialect="spark").recommend()
    spark.execute(rec.to_sql("spark", spark.qualified("sales")))
    spark.compact("sales", rec.layout)                  # rewrite existing files
    print(spark.scan_metrics("SELECT ... FROM sales WHERE ...", "sales"))
```

Engines can also time queries (`run_query`, `full_scan`) and copy tables (`copy_table`, Spark),
which [Latency and cost](latency.md) uses to compare wall-clock time before and after a
layout change and to calibrate the cost factors. `DuckDBEngine.row_groups_scanned` reports the
row groups DuckDB's Parquet reader reads over `iceberg_scan`, a check on the row-group model.

**What Spark taught the model.** Results from `experiments/spark_engine.py`
([full results](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/experiments/results/spark.md)), on 500k retail sales rows written by Spark:

- **Static filters.** Spark read exactly the files pyiceberg's planner kept, for 42 of 42
  queries.
- **Joins prune by partition only.** Spark's dynamic partition pruning reaches Iceberg as a
  runtime filter on **partition** columns. Iceberg evaluates that filter against each file's
  partition tuple, not its column statistics. Iceberg's `resultDataFiles` metric is fixed at
  planning time and misses this, so the engine counts the files left after runtime
  filtering.
- **The partition value, not the file's range.** With a transform such as `truncate(7, k)`,
  a file is read when its whole 7-key partition admits a join key, even if the file's own
  min/max would rule it out. Replay tests join filters on the transformed partition value,
  the way Iceberg does.

![Spark-measured join pruning by layout, against the two replay modes](img/spark_joins.png)

Fact-table bytes skipped on the star-join queries:

| layout | Spark measured | replay, `scope="partition"` | replay, `scope="stats"` |
|---|---:|---:|---:|
| none | 0.0% | 0.0% | 0.0% |
| `partition by [sold_date_sk]` | 44.3% | 44.3% | 44.3% |
| `partition by [sold_date_sk] sort by [item_sk]` | 44.3% | 44.3% | 66.2% |
| `sort by [sold_date_sk]` | 0.0% | 0.0% | 44.3% |
| `sort by [zorder(sold_date_sk, item_sk)]` | 0.0% | 0.0% | 65.3% |
| `partition by [truncate(7, sold_date_sk), bucket(8, item_sk)]` | 35.7% | 35.7% | 35.7% |

Replay with `scope="partition"` matches Spark on every layout. With `scope="stats"`, which is
right for Trino and pyiceberg, it would credit sorts with join pruning that Spark never
delivers. With `dialect="spark"` the advisor uses the partition scope (`"auto"`), so on Spark:

| workload | recommendation | predicted | Spark measured |
|---|---|---:|---:|
| star joins | `partition by [sold_date_sk]` | 44.3% | 44.3% |
| two-column filters | `partition by [day(event_date), channel]` | 97.0% | 97.0% |
| full mix | `partition by [sold_date_sk]` | 90.6% | 90.6% |

On the full mix, `sold_date_sk` (the day number) partitions the data the way `day(event_ts)`
does, and Spark can also use it to prune the date-dimension joins. All three are Spark-measured after running the advisor's own Spark DDL and `rewrite_data_files`.
`tests/test_spark.py` checks the same properties on a smaller table.

Spark needs Java 17+ and `pyspark<4.2`. Iceberg publishes Spark runtimes up to 4.1, and the
runtime jar is fetched from Maven Central on first use (`AIP_SPARK_PACKAGES` overrides it).
The Trino engine targets an existing server (`AIP_TRINO_URI`); it has not been run against
one here.
