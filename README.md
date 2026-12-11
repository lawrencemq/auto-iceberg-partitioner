# auto-iceberg-partitioner

Workload-driven **partitioning and clustering recommendations for Apache Iceberg tables**.
You give it a table's Iceberg metadata and the SQL that runs against it. It returns:

- a partition spec and a write ordering (linear sort or z-order), **partition first**: a
  sort or z-order is added only when it earns its extra compaction cost;
- partition specs sized so files stay healthy (128–512 MiB, a small tail of small files
  tolerated);
- the evidence behind the choice: predicted vs. current bytes skipped, and what it costs;
- the DDL to apply it (Spark first, or Trino).

Spark is the primary engine: the library ships a PySpark + Iceberg bench that writes tables
with Spark's own Iceberg writer, runs the advisor's DDL and measures what Spark actually
reads. DuckDB (pyiceberg's planner) and Trino are secondary engines.

The method follows **AutoLiquid** (*"AutoLiquid: Autonomic Data Layout Optimization for the
Databricks Lakehouse"*, PVLDB 19, 2026), adapted from Delta Liquid Clustering keys to Iceberg
partition transforms and sort orders. Internals are in [DESIGN.md](DESIGN.md).

![Measured pruning on physically rewritten Iceberg tables](docs/img/outcomes.png)

---

## Why

Iceberg reads less data only when the files themselves are organized well. The planner
prunes a data file when the file's manifest statistics, its per-column min/max and its
partition values, prove that no row can match the query. A table where every file spans the
whole date range gets **zero** pruning on a date filter, however selective the filter is. The
layout is the partition spec plus the write order, and it decides how much of every query is
wasted I/O.

Choosing that layout is hard to get right by hand:

- **The options are many.** Each column can take identity, `year/month/day/hour`,
  `bucket[N]` or `truncate[W]` partitioning, then a linear sort or a z-order over the
  remaining columns. A 20-column table has thousands of candidates.
- **The right answer depends on the workload, not the schema.** It is set by which columns
  the queries filter, how selective those filters are, how often each query runs, and how
  many bytes each reads. Usually nobody knows these numbers when the table is created.
- **Wrong choices are expensive, and most of the cost goes unnoticed.**
  - Over-partitioning makes small files.
  - A partition on a column nobody filters is pure overhead.
  - A table that started as a shuffled backfill never prunes at all.
  - Each rewrite costs a full read and write of the table, so changing layouts on a hunch
    ("thrashing") throws money away.
- **Common intuitions mislead.**
  - Star-schema queries filter the *dimension* (`d_year = 2026`), so a fact table looks
    unfiltered unless the join is followed through.
  - Streaming tables already arrive in time order but are fragmented into tiny files.
  - A nightly-batch table is often already clustered by its ingestion order.

AutoLiquid's insight is that you don't have to guess. A cheap heuristic **proposes**
candidates. **Shadow verification** then simulates each candidate on a data sample and
**measures** its pruning against the real workload. A change is applied only when the
measured gain beats both hysteresis and the cost of rewriting. This library makes that loop
available to any Iceberg table, offline, from metadata plus query logs.

## Installation

```bash
uv add auto-iceberg-partitioner            # or: pip install auto-iceberg-partitioner
uv add 'auto-iceberg-partitioner[spark]'   # + PySpark engine (needs Java 17+)
uv add 'auto-iceberg-partitioner[bench]'   # + DuckDB harness and synthetic warehouse generator
uv add 'auto-iceberg-partitioner[trino]'   # + client for an existing Trino server
```

The advisor itself needs only pyiceberg, pyarrow, numpy and sqlglot.

## Quick start

```python
from pyiceberg.catalog import load_catalog
from auto_iceberg_partitioner import Advisor, Dimension

catalog = load_catalog("prod")
table = catalog.load_table("sales.store_sales")
# or, from metadata alone: StaticTable.from_metadata("s3://.../metadata/00042-....metadata.json")

queries = [...]                      # SQL text, or (sql, weight) pairs, e.g. run counts in the window
dims = [Dimension.from_iceberg(catalog.load_table("sales.date_dim"))]  # optional: join filters

rec = Advisor(table, queries, dialect="spark", dimensions=dims).recommend()
print(rec.explain())
for stmt in rec.to_sql("spark", "prod.sales.store_sales"):     # or "trino"
    print(stmt)
```

`dialect` is the dialect of the query log (sqlglot names: `spark`, `trino`, `duckdb`, ...).
With `dialect="spark"` the advisor also models Spark's runtime filtering, which prunes joined
fact tables by partition values only (see [Engines](#engines)).

```
Table orders: 450 files, ...; current layout: partition by [-] sort by [-]
Baseline (replayed on real manifests): ... 0.0% of bytes skipped
Recommendation: CHANGE to partition by [-] sort by [o_orderdate]
  verified benefit 123.5 scans saved ...
ALTER TABLE orders WRITE ORDERED BY o_orderdate;
CALL system.rewrite_data_files(table => 'orders', strategy => 'sort', options => map('rewrite-all', 'true'));
```

The useful knobs live in `AdvisorConfig`:

- `sample_bytes` and `top_k_verify`;
- `max_key_columns`;
- `alpha` and `theta` (hysteresis);
- `partition_cost_factor`, `sort_cost_factor`, `clustering_cost_factor` (z-order) and
  `layout_preference_margin` (partition first);
- `min_file_bytes`, `max_file_bytes`, `min_healthy_bytes_share` and `max_small_file_share`
  (file-size guardrails), and `window_days`;
- `dynamic_filter_scope` (what join filters can prune; `auto` follows the dialect).

`AdvisorConfig.scaled_to(file_bytes)` shrinks the file-size guardrails for small test tables:
`file_bytes` plays the role of 512 MiB.

Passing a `FeedbackStore` keeps state across runs. That state is the paper's correction term
δ and the change count used for hysteresis.

## How it works

```mermaid
flowchart LR
    Q[SQL log<br/>+ weights] --> P[Parse scans<br/>sqlglot]
    D[Dimension tables<br/>optional] --> P
    M[Iceberg metadata<br/>manifests, specs, snapshots] --> B[Baseline replay<br/>exact, real manifests]
    P --> B
    P --> H[Heuristic candidates<br/>Eq. 2 + feedback Eq. 4]
    H --> T{Thresholds<br/>Eq. 5, top-K}
    T --> V[Shadow verification<br/>sample, simulate files, replay]
    M --> V
    V --> C{Cost gates<br/>Eq. 1, Eq. 7}
    B --> C
    C --> R[KEEP / CHANGE / REMOVE<br/>+ DDL + explanation]
    V -. Eq. 6 correction .-> H
```

1. **Telemetry → scans.** Each query is parsed with sqlglot into per-table *scans*.
   - A scan holds conjunctive single-column predicates: `=`, ranges, `IN`, `LIKE 'p%'`,
     null checks, and an envelope for `OR`s that all constrain the same column.
   - It also records the projected columns and a weight.
   - Literals are coerced to the column's Iceberg type: dates, `timestamptz`, `time`,
     decimals, UUIDs, and so on.
   - **Joins.** When dimension data is supplied, a filter on a joined dimension
     (`JOIN ... ON` or `IN (SELECT ...)`) is turned into a *dynamic filter* on the fact
     table's join key. This is the semi-join filter an engine applies at runtime:
     `IN (keys)`, or `BETWEEN min AND max` above `max_in_list` keys.
2. **Baseline.** The workload is replayed against the table's *real* manifests: per-file
   bounds, null counts and bucket partition values. The current benefit is therefore exact,
   not estimated.
3. **Candidates and the heuristic** (Eq. 2). Columns are scored by filter frequency and
   selectivity. Candidates are partition transforms sized against the table, combined with
   linear and z-order sorts of up to `max_key_columns` columns.
4. **Thresholds** (Eq. 5). Hysteresis plus a diverse top-K. The best single-column sort is
   always verified, as an anchor.
5. **Shadow verification.** Each candidate is simulated on a file-level sample:
   - the files that hold every column's global min and max are always included;
   - rows are grouped by partition, ordered (linear or z-order), and cut into shadow files
     of the table's real size, or of the compaction target for tables full of small
     streaming files;
   - every filtered column gets min/max statistics;
   - the workload is replayed against those shadow files.
6. **Decision** (Eq. 1, 7). Net benefit after each layout's own maintenance cost, a
   per-kind write-intensity gate, a partition-first preference, and a benefit-gap check that
   decides whether existing data should be rewritten.
7. **Feedback** (Eq. 6). The gap between verified and heuristic benefit corrects later
   heuristic estimates for that layout.

## The math

Notation: a workload is a set of scans $q$, each with weight $w_q$ (runs per window). The
table holds $|T|$ bytes in files $f$. A layout is $L = (\text{partition spec}, \text{sort})$.

**Benefit unit: full-table scans saved.** For one scan under layout $L$:

$$
\text{saved}(q, L) \;=\; \text{ColProj}(q)\,\Big(1 - \frac{\sum_{f \in F_q(L)} \text{bytes}(f)}{|T|}\Big)
\;-\; |F_q(L)|\,\frac{c_{\text{open}}\, S_{\text{file}}}{|T|}
$$

- $F_q(L)$ is the set of files that survive pruning.
- $\text{ColProj}(q)$ is the fraction of the table's bytes in the columns $q$ reads.
- The last term charges each opened file $c_{\text{open}}$ (default 0.02) of a full file's
  bytes $S_{\text{file}}$. This is what makes thousands of tiny partitions a loss even when
  they prune well.

The workload benefit is $B(L) = \sum_q w_q\,\text{saved}(q, L)$. Replay computes it exactly
for the current layout (real manifests) and for each candidate (shadow files).

**Heuristic estimate** (paper Eq. 2, with exponential backoff):

$$
\hat B(L) \;=\; \sum_q w_q\, \mathbb{1}[q \text{ filters a key of } L]\,\big(1-\sigma_q(L)\big)\,\text{ColProj}(q),
\qquad
\sigma_q(L) = \max\Big(\prod_{k=1}^{K} \sigma_{(k)}^{1/k},\; \tfrac{1}{N_{\text{files}}}\Big)
$$

- $\sigma_{(1)} \le \sigma_{(2)} \le \dots$ are the per-key selectivities of $q$, most
  selective first. The $1/k$ exponent discounts later keys, which cluster less well.
- Each selectivity is floored by the layout's granularity: $1/\#\text{partitions}$ for a
  partition field, and $N_{\text{files}}^{-1/K}$ for each column of a $K$-column z-order.
- A linear sort stops counting keys after the first range predicate.

**Feedback correction** (Eq. 4, 6). After verification, store
$\delta_L = \text{clip}\big((B_{\text{verified}} - \hat B)/|Q|,\,-1,\,1\big)$. Later estimates
for $L$ use $\hat B'(L) = \hat B(L) + \delta_L\,|Q|$.

**Hysteresis** (Eq. 5). A candidate must clear

$$
B_{\text{new}} \;\ge\; \max\Big(B_{\text{cur}} + \alpha^{n} - 1,\;\; \theta' B_{\text{cur}}\Big),
\qquad \theta' = 1 + (\theta - 1)\min\!\Big(1, \tfrac{B_{\text{cur}}}{B_{\max}}\Big)
$$

- $n$ counts past layout changes, read from the table's spec and sort-order history, so each
  change makes the next one harder. Defaults: $\alpha = 2$, $\theta = 1.1$.
- $\theta'$ relaxes the relative margin when the current layout is far from the best known.

**Cost** (Eq. 1). Let $W$ be the bytes written in the window. Maintaining layout $L$ on new
data costs $c_L\,W/|T|$ scan-equivalents per window. The paper uses one constant, $c = 20$, for
clustering. Here $c_L$ depends on the kind of layout, because Iceberg maintains the kinds very
differently:

| kind | what maintenance does | $c_L$ (default) |
|---|---|---:|
| partition | writers route rows to partitions; compaction bin-packs within one | $c_p = 2$ |
| linear sort | compaction sorts every rewritten file group | $c_s = 10$ |
| z-order | compaction computes interleaved keys, then sorts | $c_z = 20$ |

Costs add: `partition + sort` costs $c_p + c_s$. Rewriting existing data costs
$r\,\max(c_L, 1)$, with $r = 2$ for a read plus a write. The recommendation is CHANGE only if
the net incremental gain is positive:

$$
\Delta_L = B(L) - B_{\text{cur}} - c_L\,\frac{W}{|T|} \;>\; 0
$$

Existing data is rewritten only if the benefit gap amortizes the rewrite:
$\Delta_L \cdot \text{windows} > r\,c_L$.

**Partition first.** Let $L^*$ be the verified layout with the largest net gain $\Delta$.
Kinds are ranked by maintenance cost: none < partition < partition + sort < sort < z-order.
The advisor picks the *cheapest-ranked* verified layout $L$ with

$$
\Delta_L > 0 \quad\text{and}\quad (1 + m)\,\Delta_L \;\ge\; \Delta_{L^*},
$$

where $m$ is `layout_preference_margin` (default 0.10). A sort or z-order must therefore beat
partitioning alone by more than 10% of net gain. The best partition-only candidate is always
verified, so this comparison is measured, not guessed. When the chosen layout adds a sort, the
explanation shows a staged rollout: the partition spec alone, then with the sort.

**Write intensity** (Eq. 7):

$$
I = \frac{W/|T|}{N_{\text{scans}}}
$$

Each kind has its own gate, $I > 1/c_L$. With the defaults, a write intensity between 0.1
and 0.5 rules out sorts and z-order ($1/c_s = 0.1$) but still allows partitioning
($1/c_p = 0.5$). Above every gate the advisor keeps the current layout, or recommends
dropping an existing sort order (REMOVE_CLUSTERING).

**File-size guardrails.** A partition spec is sized before it is proposed. Given per-partition
bytes $b_p$ (estimated from the sample, or uniformly from distinct counts), Iceberg's
compaction writes

$$
n_p = \Big\lfloor \frac{b_p}{t} \Big\rfloor + \mathbb{1}\Big[b_p \bmod t > 0.75\,t\Big]
\quad(\text{at least } 1)
$$

files of balanced size $b_p / n_p$ in each partition. This is `SizeBasedFileRewriter`'s rule.
The target $t$ is the table's `write.target-file-size-bytes`, clamped to
$[\,128\,\text{MiB}/0.75,\; 512\,\text{MiB}\,]$ so balanced files land at or above the
minimum. A spec is accepted only if

- at least 85% of bytes land in files of at least 128 MiB (`min_healthy_bytes_share`), and
- at most 50% of files are smaller than that (`max_small_file_share`).

That tolerates a tail of small partitions, such as the current day, but not a spec that
shreds the table. Rejected grains fall back: temporal transforms coarsen (`hour` → `day` →
`month` → `year`), identity on a high-cardinality column becomes `bucket` or `truncate`, and
bucket counts shrink until files are healthy. A table smaller than two minimum-size files is
not partitioned at all. Each rejection is listed in `rec.rejected_partitions` and in the
explanation.

**Sampling bias correction (an addition to the paper).** A shadow file holds $m$ sampled rows
standing for $n = m/\text{fraction}$ real rows. Extremes of $m$ draws are less extreme than
extremes of $n$, so tail predicates such as `amount >= 500` look more selective than they
are. The effect is strongest with small partitions.

The correction works in rank space, using only the uniformly sampled rows. Let $[a, b]$ be a
file's sampled rank range, with support estimate $[a - g,\, b + g]$ where $g = (b-a)/(m-1)$.
The bounds are widened to the expected extremes of $n$ draws:

$$
\text{lo} = s_{\text{lo}} + \frac{s_{\text{hi}}-s_{\text{lo}}}{n+1},
\qquad
\text{hi} = s_{\text{lo}} + \frac{(s_{\text{hi}}-s_{\text{lo}})\,n}{n+1}
$$

Here $s_{\text{lo}} = a - g$ and $s_{\text{hi}} = b + g$. Properties:

- At $n = m$ this is the identity.
- Columns the layout determines are tied within a file ($a = b$), so they are left alone.
- Partition source columns are never widened.

**Accuracy metric.** The verifier is scored as in the paper's Figure 9. The metric is $R^2$
between predicted and observed per-scan bytes fractions across all (scan, layout) pairs. The
observed values come from pyiceberg's planner on the physically written layout.

## Outcomes

The numbers below come from `experiments/report.py`
([full report](experiments/results/report.md)). That script builds each scenario and runs the
advisor with the file-size guardrails scaled to the test tables
(`AdvisorConfig.scaled_to`: each table's full file plays the role of a 512 MiB file). It then physically writes the current layout, the expert single-column key, the
recommendation and every verified candidate to a local Iceberg catalog, and measures pruning
with **pyiceberg's own planner**. The planner is a separate implementation from this library's
replay, so the check is not circular.

Datasets:

- **TPC-H SF1**: 6M lineitem rows, about 450 files per table, 22 query templates × 5 literal
  variants, 10% sample.
- **Retail warehouse** (`auto_iceberg_partitioner.warehouse`):
  - 1M sales rows over 60 days, with three dimension tables;
  - 15 query templates, weighted from hourly dashboards down to occasional investigations;
  - types: `uuid`, `timestamptz`, `time`, `decimal`, `float`, `double`, `boolean`, nullable
    strings, `date`, `int` and `long`;
  - skewed customers and countries;
  - written three ways: a shuffled **backfill**, a **nightly batch**, and an uncompacted
    **streaming** sink that leaves about 10× smaller files with 5% late arrivals.

| scenario | advisor | current | expert key | **recommended** | predicted | files |
|---|---|---:|---:|---:|---:|---:|
| TPC-H lineitem | `partition by [month(l_shipdate)] sort by [l_shipmode, l_receiptdate]` | 0.0% | 29.0% | **33.1%** | 33.1% | 446 → 477 |
| TPC-H orders | `partition by [month(o_orderdate)]` | 0.0% | 37.0% | **36.6%** | 36.6% | 450 → 475 |
| Retail, backfill | `partition by [day(event_ts)]` | 0.1% | 90.0% | **90.1%** | 90.1% | 215 → 240 |
| Retail, nightly batch | KEEP (already time-clustered) | 90.1% | 90.0% | **90.1%** | 90.1% | 240 |
| Retail, streaming | `partition by [day(event_ts)]` + compaction | 86.5% | 90.0% | **90.1%** | 90.1% | 2160 → 240 |
| Retail, star joins, no dimension data | KEEP (sees no filters) | 0.0% | 43.9% | 0.0% | 0.0% | 215 |
| Retail, star joins, with dimensions | `partition by [sold_date_sk] sort by [item_sk]` | 0.0% | 43.9% | **79.9%** | 79.9% | 215 → 240 |

All values are bytes skipped by file pruning, weighted by query frequency. "Expert key" is a
single-column sort on the obvious date key: the paper's Table 2 choice for TPC-H, and
`event_ts` or `sold_date_sk` for the retail table.

What this shows:

- **Partition first, sort only when it pays.** Every change starts with a partition spec.
  - On orders and the retail tables a partition alone (`month(o_orderdate)`,
    `day(event_ts)`) matches the expert's sort, to within 0.4 points, and costs far less to
    maintain: writers route rows, compaction only bin-packs.
  - On lineitem the advisor adds a sort, because it earns its cost: 33.1% skipped vs 29.0%
    for the expert key and 28.9% for `month(l_shipdate)` alone. A z-order candidate measured
    33.3%, but it is costlier to maintain and not 10% better net, so the cheaper linear
    sort wins.
  - Partitions stay healthy: file counts barely change (446 → 477, 215 → 240), because
    grains that would shred files, such as `hour(event_ts)`, are rejected by
    the file-size check.
- **It knows when to do nothing.** The nightly-batch table is already time-clustered by its
  ingestion order. The best candidate would gain 0.1 points, below the hysteresis bar, so
  the answer is KEEP. A rewrite there would cost two full table passes for nothing. On a
  write-heavy table the write-intensity gate likewise refuses to add clustering (see the
  tests).
- **Streaming: the win is compaction.** Bytes skipped rise only from 86.5% to 90.1%, but the
  file count falls 9×, from 2,160 to 240. The advisor detects the small files: its notes
  say "typical file holds 465 rows vs 5,000 at the target size". It simulates candidates as
  compacted files, and the compacted layout was predicted to within 0.1 point.
- **Joins need dimension data.** In a star schema the fact table's filters are on the
  dimensions.
  - Without dimension data the advisor sees nothing to optimize; that answer is correct but
    unhelpful.
  - With dimensions it derives the runtime semi-join filters and recommends
    `partition by sold_date_sk, sort by item_sk`. That layout skips **79.9%** of fact-table
    bytes on the join queries, against 43.9% for the obvious date sort and 0% today.
  - This report measures with pyiceberg's planner, which prunes join filters with file
    statistics as Trino does. Spark prunes them by partition values only, so on Spark the
    sort adds nothing for these joins and the advisor recommends the partition alone (see
    [Engines](#engines)).
  - Join results are unchanged when only the pruned files are read; DuckDB checks this in
    the tests.
- **Predictions match reality.** Every "predicted" value above was made before the layout
  existed, from a 10% sample. Each is within 0.1 point of what the physically rewritten table
  delivered.

### Verifier accuracy

![Verifier accuracy](docs/img/verifier_accuracy.png)

Each point is one (query, candidate layout) pair: x is the bytes fraction predicted by shadow
simulation, y is what pyiceberg's planner reads after the layout is physically written. The
paper reports R² = 0.998 on Databricks; here it is ≈ 0.9999 for TPC-H and for the warehouse.
The warehouse covers uuid buckets, decimal truncation and hour partitions of `timestamptz`.

![Verifier accuracy vs. sample size](docs/img/sample_fraction.png)

Accuracy depends on how many sampled rows land in each shadow file, more than on the sampled
fraction. At SF1 even a 1% file sample predicts nearly perfectly, with R² of 0.9997. At SF0.1
the same 1% leaves too few rows per shadow file: R² falls to 0.964 at 1% and 0.991 at 2%, and
recovers to ≥ 0.999 from 5% up. The advisor flags this case in its notes
(`low_density`), and the default `sample_bytes` (20 GiB) keeps real tables far from it.

### Why verify instead of trusting the heuristic

![Heuristic vs measured](docs/img/heuristic_vs_measured.png)

Among the verified candidates, the heuristic's ranking barely predicts the measured outcome.
On lineitem the heuristic's top pick measured 31.9% skipped, 1.4 points below the best
measured layout (33.3%).
This is the paper's central argument, and it holds here too: a cheap estimator is good for
*proposing* candidates, but the choice has to be *measured*.

### Impact

- **Cost.** On engines that bill per byte scanned (Athena, BigQuery-style external tables,
  Trino and Spark clusters sized by I/O), skipped bytes are saved money. Going from 0% to
  33% skipped is a third off every lineitem scan. Going from 0% to 90% skipped on the
  backfilled sales table means reading **10× less**, from a daily partition alone, with no
  sort to maintain.
- **Latency.** Fewer files to open and fewer row groups to decode. Compacting a streaming
  table removes 90% of file opens and manifest entries.
- **Safety.** Hysteresis, cost gates and one-time verification mean a recommendation is made
  only when the measured gain pays for the rewrite. Re-running on an already-optimized table
  returns KEEP (tested).

## Engines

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

**What Spark taught the model.** Results from `experiments/spark_engine.py`
([full results](experiments/results/spark.md)), on 500k retail sales rows written by Spark:

- **Static filters.** Spark read exactly the files pyiceberg's planner kept, for 42 of 42
  queries.
- **Joins prune by partition only.** Spark's dynamic partition pruning reaches Iceberg as a
  runtime filter on **partition** columns. Iceberg evaluates that filter against each file's
  partition tuple, not its column statistics. Iceberg's `resultDataFiles` metric is fixed at
  planning time and misses this, so the engine counts the files left after runtime
  filtering.

Fact-table bytes skipped on the star-join queries:

| layout | Spark measured | replay, `scope="partition"` | replay, `scope="stats"` |
|---|---:|---:|---:|
| none | 0.0% | 0.0% | 0.0% |
| `partition by [sold_date_sk]` | 44.3% | 44.3% | 44.3% |
| `partition by [sold_date_sk] sort by [item_sk]` | 44.3% | 44.3% | 66.2% |
| `sort by [sold_date_sk]` | 0.0% | 0.0% | 44.3% |
| `sort by [zorder(sold_date_sk, item_sk)]` | 0.0% | 0.0% | 65.3% |

Replay with `scope="partition"` matches Spark on every layout. With `scope="stats"`, which is
right for Trino and pyiceberg, it would credit sorts with join pruning that Spark never
delivers. With `dialect="spark"` the advisor uses the partition scope (`"auto"`), so on Spark:

| workload | recommendation | predicted | Spark measured |
|---|---|---:|---:|
| star joins | `partition by [sold_date_sk]` | 44.3% | 44.3% |
| full mix | `partition by [day(event_ts)]` | 87.3% | 87.3% |

Both are Spark-measured after running the advisor's own Spark DDL and `rewrite_data_files`.
`tests/test_spark.py` checks the same properties on a smaller table.

Spark needs Java 17+ and `pyspark<4.2`. Iceberg publishes Spark runtimes up to 4.1, and the
runtime jar is fetched from Maven Central on first use (`AIP_SPARK_PACKAGES` overrides it).
The Trino engine targets an existing server (`AIP_TRINO_URI`); it has not been run against
one here.

## Testing: confirm or deny against ground truth

The test suite (`pytest`, about 3 minutes) uses DuckDB for data generation, exact counts and
join execution, and pyiceberg as the independent pruning oracle.

| area | checks |
|---|---|
| Pruning semantics | Replay of real manifests equals pyiceberg's planner, file for file. Covered: 9 TPC-H layouts; the 3 ingestion modes; 10 type-diverse layouts (boolean identity, `day`/`hour(timestamptz)`, `month(date)`, `bucket` on uuid and string, `truncate` on decimal and long, sorts on `time`, `float`, `double` and nullable strings, z-order). |
| Selectivity | Sample selectivity equals DuckDB's exact `count(*) FILTER (...)` for every predicate type and Iceberg primitive. |
| Verification | Shadow predictions vs. physically written layouts: R² ≥ 0.97–0.99 on TPC-H at 10–100% samples, ≥ 0.95 on the warehouse at 25%, with per-layout mean error ≤ 2–3 points. |
| Ingestion | Backfill gives about 0% time pruning. Batch gives over 90%. Streaming gives over 85% but less than batch. Small files are detected. The compacted streaming recommendation is predicted to within 3 points, and its files land near the target size. The write-intensity gate holds on a live streaming table. |
| Joins | Templates yield dynamic filters on the right keys, and none without dimension data. Reading only the pruned files gives exactly the full join result. The dimension-aware advisor beats the dimension-blind one on measured bytes. |
| Spark | Spark-written tables: scan files equal the planner's for static filters; joins prune by partition only, as replay with `scope="partition"` predicts; advisor DDL runs on Spark and the measured bytes skipped match the prediction; distribution mode and compaction. |
| Policy | Partition-first selection; per-kind cost and write gates; Iceberg's file-count rule; over-fine grains rejected; small tables not partitioned; staged rollout. |
| Advisor | Matches or beats the expert key on lineitem; recovers `o_orderdate`; no thrash after apply; cost gating; REMOVE_CLUSTERING on write-heavy tables; heuristic-only mode; `StaticTable`; feedback; DDL. |

The ground-truth tests have caught real bugs:

- File-level sampling missed the edge values of an ingestion-ordered column; fixed with
  extreme-aware sampling.
- Iceberg `truncate` on decimals applies to the unscaled value.
- pyiceberg decodes UUID bounds as bytes.
- Sampled shadow files understated the tails of small partitions; fixed with the rank-space
  correction above.

## Development

The project is managed with [uv](https://docs.astral.sh/uv/); `uv.lock` pins every dependency.

```bash
uv sync                                         # creates .venv with the library + dev group (tests, spark, report)
uv run pytest -m 'not spark'                    # skip the PySpark tests (they need Java)
uv run experiments/spark_engine.py              # Spark join/DDL results -> experiments/results/spark.md
uv run pytest                                   # ~3 min at SF0.1; AIP_TPCH_SF=0.01 uv run pytest for faster runs
uv run experiments/report.py --sf 1             # re-runs all scenarios, writes docs/img/*.png and results/report.md
uv run experiments/report.py --charts-only      # re-render charts from results/report.json
uv run experiments/viability.py --sf 1          # per-candidate TPC-H detail
```

If DuckDB cannot download its `tpch` extension itself, for example behind an HTTPS proxy,
`bench.load_tpch_extension` downloads it with Python's `urllib`, which honours `HTTPS_PROXY`.

## Limitations

- **Synthetic data only.** Both datasets are synthetic. The retail warehouse is skewed and
  type-diverse, but it is not a production query log.
- **Data skipping, not latency.** The metric is bytes and files pruned, not query latency.
  Row-group (Parquet page index) pruning inside files is not modeled.
- **Scope of the model.**
  - Top-level primitive columns only; no nested fields.
  - One partition field per candidate.
  - Delete files are ignored when profiling and sampling.
- **Z-order is circular in the tests.** Iceberg metadata cannot record z-order, so the DDL is
  a `rewrite_data_files` call. Z-ordered tables in the tests are written with this library's
  own z-order function, so those particular accuracy checks are partly circular.
- **Cost constants come from the paper.** Clustering ≈ 20× a read and the rewrite factor 2
  are not measured on Iceberg engines. Tune `clustering_cost_factor` for your engine.
- **Dynamic filters depend on the engine.** Spark prunes them by partition values only
  (modeled); Trino also uses file statistics. Engines that apply no runtime filters get
  no join benefit at all: set `dynamic_filter_scope="partition"` and leave join keys
  unpartitioned, or omit the dimension data.
