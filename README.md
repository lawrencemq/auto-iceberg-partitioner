# auto-iceberg-partitioner

Workload-driven **partitioning and clustering recommendations for Apache Iceberg tables**.
You give it a table's Iceberg metadata and the SQL that runs against it. It returns:

- a partition spec and a write ordering (linear sort or z-order);
- the evidence behind the choice: predicted vs. current bytes skipped, and what it costs;
- the DDL to apply it (Spark or Trino).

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

## Quick start

```python
from pyiceberg.catalog import load_catalog
from auto_iceberg_partitioner import Advisor, Dimension

catalog = load_catalog("prod")
table = catalog.load_table("sales.store_sales")
# or, from metadata alone: StaticTable.from_metadata("s3://.../metadata/00042-....metadata.json")

queries = [...]                      # SQL text, or (sql, weight) pairs, e.g. run counts in the window
dims = [Dimension.from_iceberg(catalog.load_table("sales.date_dim"))]  # optional: join filters

rec = Advisor(table, queries, dialect="trino", dimensions=dims).recommend()
print(rec.explain())
for stmt in rec.to_sql("spark"):     # or "trino"
    print(stmt)
```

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
- `clustering_cost_factor` and `window_days`.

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
6. **Decision** (Eq. 1, 7). Net benefit after the clustering cost, a write-intensity gate,
   and a benefit-gap check that decides whether existing data should be rewritten.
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

**Cost** (Eq. 1). Let $W$ be the bytes written in the window. Clustering new data costs
$c\,W/|T|$ scan-equivalents per window, with $c = 20$ as in the paper. Rewriting existing data
costs $r\,c$, with $r = 2$ for a read plus a write. The recommendation is CHANGE only if the net
incremental gain is positive:

$$
\Delta = B_{\text{new}} - B_{\text{cur}} - c\,\frac{W}{|T|} \;>\; 0
$$

Existing data is rewritten only if the benefit gap amortizes the rewrite:
$\Delta \cdot \text{windows} > r\,c$.

**Write intensity** (Eq. 7):

$$
I = \frac{W/|T|}{N_{\text{scans}}}
$$

When $I > 1/c$, clustering costs more than the scans can recover. The advisor then keeps an
unordered layout, or recommends dropping an existing sort order (REMOVE_CLUSTERING).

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
advisor. It then physically writes the current layout, the expert single-column key, the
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
| TPC-H lineitem | `partition by [l_shipmode] sort by zorder(l_shipdate, l_receiptdate)` | 0.0% | 29.0% | **33.3%** | 33.3% | 446 → 443 |
| TPC-H orders | `sort by [o_orderdate]` | 0.0% | 37.0% | **37.0%** | 37.0% | 450 → 452 |
| Retail, backfill | `sort by [event_ts]` | 0.1% | 90.0% | **90.0%** | 90.1% | 215 → 216 |
| Retail, nightly batch | KEEP (already time-clustered) | 90.1% | 90.0% | **90.1%** | 90.1% | 240 |
| Retail, streaming | `sort by [event_ts]` + compaction | 86.5% | 90.0% | **90.0%** | 90.0% | 2160 → 216 |
| Retail, star joins, no dimension data | KEEP (sees no filters) | 0.0% | 43.9% | 0.0% | 0.0% | 215 |
| Retail, star joins, with dimensions | `partition by [sold_date_sk] sort by [item_sk]` | 0.0% | 43.9% | **79.9%** | 79.9% | 215 → 240 |

All values are bytes skipped by file pruning, weighted by query frequency. "Expert key" is a
single-column sort on the obvious date key: the paper's Table 2 choice for TPC-H, and
`event_ts` or `sold_date_sk` for the retail table.

What this shows:

- **It finds what an expert would, and sometimes more.** On lineitem it beats the paper's
  expert key, 33.3% vs 29.0% bytes skipped, by partitioning on the low-cardinality
  `l_shipmode` and z-ordering the two date columns most queries filter. On orders and the
  backfilled sales table it recovers the expert key exactly.
- **It knows when to do nothing.** The nightly-batch table is already time-clustered by its
  ingestion order. The best candidate would gain 0.1 points, below the hysteresis bar, so
  the answer is KEEP. A rewrite there would cost two full table passes for nothing. On a
  write-heavy table the write-intensity gate likewise refuses to add clustering (see the
  tests).
- **Streaming: the win is compaction.** Bytes skipped rise only from 86.5% to 90.0%, but the
  file count falls 10×, from 2,160 to 216. The advisor detects the small files: its notes
  say "typical file holds 465 rows vs 5,000 at the target size". It simulates candidates as
  compacted files, and the compacted layout was predicted to within 0.1 point.
- **Joins need dimension data.** In a star schema the fact table's filters are on the
  dimensions.
  - Without dimension data the advisor sees nothing to optimize; that answer is correct but
    unhelpful.
  - With dimensions it derives the runtime semi-join filters and recommends
    `partition by sold_date_sk, sort by item_sk`. That layout skips **79.9%** of fact-table
    bytes on the join queries, against 43.9% for the obvious date sort and 0% today.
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
the same 1% leaves too few rows per shadow file: R² falls to 0.92 at 1% and 0.986 at 2%, and
recovers to ≥ 0.999 from 5% up. The advisor flags this case in its notes
(`low_density`), and the default `sample_bytes` (20 GiB) keeps real tables far from it.

### Why verify instead of trusting the heuristic

![Heuristic vs measured](docs/img/heuristic_vs_measured.png)

Among the verified candidates, the heuristic's ranking barely predicts the measured outcome.
On lineitem the heuristic's top pick is a full point worse than the best measured layout.
This is the paper's central argument, and it holds here too: a cheap estimator is good for
*proposing* candidates, but the choice has to be *measured*.

### Impact

- **Cost.** On engines that bill per byte scanned (Athena, BigQuery-style external tables,
  Trino and Spark clusters sized by I/O), skipped bytes are saved money. Going from 0% to
  33% skipped is a third off every lineitem scan. Going from 0% to 90% skipped on the
  backfilled sales table means reading **10× less**.
- **Latency.** Fewer files to open and fewer row groups to decode. Compacting a streaming
  table removes 90% of file opens and manifest entries.
- **Safety.** Hysteresis, cost gates and one-time verification mean a recommendation is made
  only when the measured gain pays for the rewrite. Re-running on an already-optimized table
  returns KEEP (tested).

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
uv sync                                         # creates .venv with the library + dev group (tests, report)
uv run pytest                                   # ~3 min at SF0.1; AIP_TPCH_SF=0.01 uv run pytest for faster runs
uv run experiments/report.py --sf 1             # re-runs all scenarios, writes docs/img/*.png and results/report.md
uv run experiments/report.py --charts-only      # re-render charts from results/report.json
uv run experiments/viability.py --sf 1          # per-candidate TPC-H detail
```

To use the library in another project (it is not on PyPI yet), add it from git:
`uv add 'auto-iceberg-partitioner @ git+https://github.com/lawrencemq/auto-iceberg-partitioner'`.
Add the `bench` extra (`auto-iceberg-partitioner[bench] @ git+...`) for the DuckDB harness and
warehouse generator.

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
- **Dynamic filters assume the engine applies them.** Spark's DPP, Trino's dynamic filtering
  and similar engines do; others may not.
