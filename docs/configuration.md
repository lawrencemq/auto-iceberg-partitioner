# Configuration

## Inputs

```python
Advisor(table, queries, *, table_name=None, dialect=None, config=None,
        feedback=None, dimensions=None)
```

- **`table`**: a pyiceberg `Table`, from `catalog.load_table(...)`, or from metadata alone
  with `StaticTable.from_metadata("s3://.../metadata/00042-....metadata.json")`.
- **`queries`**: SQL text, or `(sql, weight)` pairs where the weight is how often the query
  runs in the window (e.g. run counts from your query log).
- **`dialect`**: the SQL dialect of the query log, using sqlglot names: `spark`, `trino`,
  `duckdb`, ... It also selects how join filters are modeled: with `spark`, they prune by
  partition values only (see [Engines](engines.md)).
- **`dimensions`**: optional dimension tables (`Dimension.from_iceberg(...)` or
  `Dimension.from_arrow(...)`). They let filters on joined tables count as filters on the
  fact table, as an engine's runtime join filtering would apply them.
- **`feedback`**: a `FeedbackStore` keeps state across runs: the paper's correction term δ
  and the change count used for hysteresis.

## Outputs

`recommend()` returns a `Recommendation`:

- `action`: `keep`, `change` or `remove_clustering`;
- `layout`: the partition spec and sort, with its `kind` (`partition`, `partition+sort`,
  `sort`, `zorder`);
- `explain()`: the evidence, as text;
- `to_sql("spark" | "trino", table)`: the DDL to apply it;
- `partition_only`, `partition_sizing`, `partition_specs` and `rejected_partitions`: the partition-first and
  file-size details.

## `AdvisorConfig`

| setting | what it controls |
|---|---|
| `sample_bytes`, `top_k_verify` | how much data is sampled, and how many candidates are verified |
| `max_key_columns` | the most columns in one layout (default 3) |
| `alpha`, `theta` | hysteresis: how much better a new layout must be before changing |
| `partition_cost_factor`, `sort_cost_factor`, `clustering_cost_factor` | maintenance cost of partitioning (2), linear sorts (10) and z-order (20) |
| `layout_preference_margin` | how much better (net) a costlier kind must be to win (10%) |
| `min_file_bytes`, `max_file_bytes` | healthy file size range (128–512 MiB) |
| `min_healthy_bytes_share`, `max_small_file_share` | the file-size check on partition specs (85%, 50%) |
| `max_partition_fields` | fields per partition spec (2; 1 turns multi-field specs off; 3+ allowed) |
| `max_multi_field_specs`, `pairs_per_column_pair` | how many two-field specs are considered (6, 2 per column pair) |
| `row_group_pruning` | credit row-group skipping inside files, from Parquet footers (off) |
| `max_footer_reads`, `rows_per_row_group` | footers read for the baseline (2,000, largest files first); row-group size for shadow files (default: learned from the footers) |
| `window_days` | the window for write intensity and query weights |
| `dynamic_filter_scope` | what join filters can prune: `partition`, `stats`, or `auto` (from the dialect) |

The cost factors can be measured instead of assumed: `latency.calibrate(engine, table,
layouts)` times a full scan and a rewrite in each layout kind, and `Calibration.apply(cfg)`
returns the config with the measured factors. See [Latency and cost](latency.md).

`AdvisorConfig.scaled_to(file_bytes)` shrinks the file-size guardrails for small test
tables: `file_bytes` plays the role of 512 MiB. The math behind each setting is in
[The math](math.md).
