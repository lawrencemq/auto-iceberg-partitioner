# Outcomes

The numbers below come from `experiments/report.py`
([full report](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/experiments/results/report.md)). That script builds each scenario and runs the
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
| TPC-H lineitem | `partition by [month(l_shipdate), l_shipmode]` | 0.0% | 29.0% | **33.6%** | 33.6% | 446 → 587 |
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
  - On lineitem a second partition field does the work a sort used to: `month(l_shipdate),
    l_shipmode` skips 33.6%, against 29.0% for the expert key and 28.9% for
    `month(l_shipdate)` alone. It beats the earlier recommendation, the month partition plus
    a `l_shipmode, l_receiptdate` sort (33.1%), and needs no sort to maintain. See
    [Partition specs](partitioning.md).
  - Partitions stay healthy: file counts stay within the file-size rules (446 → 587 with
    seven ship modes per month, 215 → 240), because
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
    [Engines](engines.md)).
  - Join results are unchanged when only the pruned files are read; DuckDB checks this in
    the tests.
- **Predictions match reality.** Every "predicted" value above was made before the layout
  existed, from a 10% sample. Each is within 0.1 point of what the physically rewritten table
  delivered.

## Verifier accuracy

![Verifier accuracy](img/verifier_accuracy.png)

Each point is one (query, candidate layout) pair: x is the bytes fraction predicted by shadow
simulation, y is what pyiceberg's planner reads after the layout is physically written. The
paper reports R² = 0.998 on Databricks; here it is ≈ 0.9999 for TPC-H and for the warehouse.
The warehouse covers uuid buckets, decimal truncation and hour partitions of `timestamptz`.

![Verifier accuracy vs. sample size](img/sample_fraction.png)

Accuracy depends on how many sampled rows land in each shadow file, more than on the sampled
fraction. At SF1 even a 1% file sample predicts nearly perfectly, with R² of 0.9996. At SF0.1
the same 1% leaves too few rows per shadow file: R² falls to 0.964 at 1% and 0.991 at 2%, and
recovers to ≥ 0.999 from 5% up. The advisor flags this case in its notes
(`low_density`), and the default `sample_bytes` (20 GiB) keeps real tables far from it.

## Why verify instead of trusting the heuristic

![Heuristic vs measured](img/heuristic_vs_measured.png)

Among the verified candidates, the heuristic's ranking barely predicts the measured outcome.
On lineitem the heuristic's top pick measured 31.9% skipped, 1.4 points below the best
measured layout (33.3%).
This is the paper's central argument, and it holds here too: a cheap estimator is good for
*proposing* candidates, but the choice has to be *measured*.

## Impact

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
