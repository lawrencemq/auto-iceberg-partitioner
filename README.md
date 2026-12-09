# auto-iceberg-partitioner

Workload-driven **partitioning and clustering recommendations for Apache Iceberg tables**.
Give it a table's Iceberg metadata and the SQL that runs against it. It returns a partition
spec and a write ordering (linear sort or z-order), the evidence for the choice, and the DDL
to apply it.

The approach follows **AutoLiquid** (Nakandala et al., *"AutoLiquid: Autonomic Data Layout
Optimization for the Databricks Lakehouse"*, PVLDB 19(12), 2026):

1. a cheap heuristic proposes candidate layouts;
2. **shadow verification** simulates each candidate on sampled data and replays the workload's
   predicates against the simulated file statistics;
3. a change is recommended only if it clears hysteresis and cost thresholds.

The paper only chooses Delta Liquid Clustering keys. This library adapts the method to
Iceberg partition transforms and sort orders. See [DESIGN.md](DESIGN.md).

## Quick start

```python
from pyiceberg.catalog import load_catalog
from auto_iceberg_partitioner import Advisor

table = load_catalog("prod").load_table("sales.store_sales")
# or, from metadata alone: StaticTable.from_metadata("s3://.../metadata/00042-....metadata.json")

queries = [...]                      # SQL text, or (sql, weight) pairs, e.g. run counts
rec = Advisor(table, queries, dialect="trino").recommend()

print(rec.explain())
for stmt in rec.to_sql("spark"):     # or "trino"
    print(stmt)
```

Example output (TPC-H SF1 `orders`, TPC-H workload):

```
Table orders: 450 files, ...; current layout: partition by [-] sort by [-]
Baseline (replayed on real manifests): ... 0.0% of bytes skipped
Recommendation: CHANGE to partition by [-] sort by [o_orderdate]
  verified benefit 123.5 scans saved ...
ALTER TABLE orders WRITE ORDERED BY o_orderdate;
CALL system.rewrite_data_files(table => 'orders', strategy => 'sort', options => map('rewrite-all', 'true'));
```

Useful knobs live in `AdvisorConfig`, e.g. `sample_bytes`, `top_k_verify`, `max_key_columns`,
`alpha`/`theta` (hysteresis), and `clustering_cost_factor`. Pass a `FeedbackStore` to keep the
paper's learning across runs: feedback re-ranking (Eq. 4/6) and the change count used for
hysteresis.

## How it works

| Stage (paper) | Here |
|---|---|
| 1. Telemetry | SQL parsed with sqlglot into per-table scans: conjunctive single-column predicates (`=`, ranges, `IN`, `LIKE 'p%'`, null checks, OR envelopes) and projected columns |
| 2. Candidates | Eq. 2, `sum w * (1 - sigma) * ColProj`, with the paper's backoff for multi-column keys; candidates include partition transforms (time grains, identity, `bucket[N]`, `truncate[W]`) sized against the table's file size |
| 3. Feedback | correction `delta_K` from earlier verifications (optional `FeedbackStore`) |
| 4. Thresholds | exponential hysteresis `B_cur + alpha^n - 1`, relative margin `theta`; top-K verification set with a diversity cap and a single-column anchor |
| 5. Shadow verification | file-level sample that always includes the files holding each column's extremes; rows grouped by partition, ordered (linear / z-order), cut into shadow files of the table's real size; min/max imputed for every filtered column; workload replayed |
| 6. Decision | net-benefit check against clustering cost (Eq. 1), write-intensity gate (Eq. 7), benefit-gap check that decides whether to rewrite existing data |
| 7. Feedback | `delta_K = (B_verified - B_estimated) / |Q|`, clamped to [-1, 1] |

The baseline is exact rather than estimated: the workload is replayed against the table's
real manifests (per-file min/max, null counts, bucket partition values).

## Does it work? DuckDB-backed validation

`auto_iceberg_partitioner.bench` uses DuckDB to generate TPC-H data. It physically writes any
candidate layout to a local Iceberg catalog, using DuckDB `ORDER BY` for linear sorts, and
measures ground-truth pruning with **pyiceberg's own planner**. That planner is a separate
implementation from this library's replay, so the checks are not circular.

TPC-H SF1, 10% file sample ([full report](experiments/results/viability_sf1.md)):

| table | unclustered | expert key (paper Table 2) | recommended | verifier R² |
|---|---:|---:|---:|---:|
| lineitem | 0.0% | `l_shipdate`: 29.1% | `partition by [l_shipmode] sort by zorder(l_shipdate, l_receiptdate)`: **33.3%** | 1.0000 |
| orders | 0.0% | `o_orderdate`: 37.0% | `o_orderdate`: **37.0%** | 1.0000 |

(bytes skipped across the workload, measured on the physically written tables)

The test suite checks the following against ground truth:

- replay of real manifests matches pyiceberg's planner exactly, for 9 layouts including
  month, identity, bucket and truncate partitions;
- sample selectivities match DuckDB `count(*) FILTER (...)` exactly;
- shadow-verification predictions match physically written layouts with R² ≥ 0.97 at a 10%
  sample (observed: about 0.998);
- the advisor matches or beats the expert key on lineitem and recovers `o_orderdate` on
  orders;
- applying a recommendation and re-running the advisor gives KEEP (no thrashing).

Two bugs were caught this way:

- File-level sampling missed the edge values of an ingestion-ordered column.
- Iceberg `truncate` on decimals applies to the unscaled value.

## Development

```bash
uv venv && uv pip install -e ".[test]"
pytest                                   # ~2 min at SF0.1; AIP_TPCH_SF=0.01 for ~1 min
python experiments/viability.py --sf 1   # writes experiments/results/viability_sf1.md
```

If DuckDB cannot download its `tpch` extension itself (for example behind an HTTPS proxy),
`bench.load_tpch_extension` downloads it with Python's `urllib`, which honours `HTTPS_PROXY`.

## Limitations (first pass)

- Evaluated only on TPC-H, which is uniform synthetic data. Skewed, real workloads are the next test.
- The metric is data skipping (bytes and files pruned), not query latency.
- Top-level primitive columns only: no nested fields. One partition field per candidate.
- Delete files are ignored when profiling and sampling.
- Iceberg metadata cannot record z-order, so for z-order recommendations the DDL is a
  `rewrite_data_files` call. Z-ordered tables in the tests are written with this library's
  own z-order function, so those particular accuracy checks are partly circular.
- The cost constants (clustering costs about 20x a read, rewrite factor 2) come from the paper,
  not from measurements on Iceberg engines.
