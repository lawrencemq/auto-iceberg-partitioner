# Design

This library adapts AutoLiquid (PVLDB 19(12):4023–4035, 2026) from Delta Liquid
Clustering keys to Iceberg partition specs and write orderings.

## The paper in brief

A closed loop over a 30-day window of scan telemetry:

1. **Telemetry**: predicates, selectivities, files pruned/read, and column projection ratio per scan.
2. **Candidates**: drop columns that are filtered rarely, then score each key with
   `B(K) = sum_q 1[q filters K] (1 - sigma(q,K)) ColProj(q)` (Eq. 2). Multi-column keys
   are combinations of the top single columns (at most 2), with
   `sigma = prod_k sigma_k^(1/k)`.
3. **Feedback re-ranking**: `B' = B + delta_K |Q|` (Eq. 4).
4. **Thresholds**: baseline from Eq. 2 on the current key, or the observed pruning rate
   (Eq. 3); `B_new >= B_cur + alpha^n - 1` with alpha≈2 (Eq. 5); relative margin theta≈1.1; top-6.
5. **Shadow verification**: file-level sample (≤200 GB), KD-tree per candidate, leaves become
   shadow files, min/max imputed for all skipping columns, historical predicates replayed.
   R² = 0.998 against post-clustering pruning.
6. **Commit** if better; objective `max ΔScanCost_read − ClusteringCost_write`
   (Eq. 1), with write cost about `2·20·|T|`.
7. **Feedback**: `delta_K = (B_verified − B̂)/|Q|`, clamped to [−1, 1] (Eq. 6).

The paper also gates write-heavy tables (Eq. 7) and runs a benefit-gap analysis to choose
between incremental and full re-clustering.

## Mapping to Iceberg

| Paper | Iceberg / this library |
|---|---|
| Clustering key + KD-tree | sort order (linear) or z-order (`rewrite_data_files`) |
| (not covered by the paper) | partition spec: `identity`, `year/month/day/hour`, `bucket[N]`, `truncate[W]` |
| Optimizer selectivity | exact on the verification sample; or from manifest bounds (`BoundsSelectivity`) |
| Observed-pruning baseline (Eq. 3) | **exact** replay against the real manifests |
| Incremental vs. full re-cluster | spec and sort-order changes affect only new writes; `rewrite_data_files` for old data |
| Write intensity | snapshot summaries (`added-files-size`) within the window |
| Change count `n` | extra partition specs and sort orders in the metadata (or the `FeedbackStore`) |

## Module map

```
workload.py     SQL -> Scan(predicates, projected columns, weight); constant folding, OR envelopes,
                dynamic (semi-join) filters from dimension data
joins.py        Dimension tables: matching join keys for a dimension filter -> IN / BETWEEN
values.py       one comparable value domain per column (floats / strings)
metadata.py     TableProfile: FileSet of per-file bounds, null counts, bucket ids; history; writes
predicates.py   file-level pruning (min/max + bucket projection), row-level masks, pyiceberg exprs
selectivity.py  sigma(q, c): SampleSelectivity (exact on sample), BoundsSelectivity (manifests)
transforms.py   Iceberg partition transforms on encoded arrays (Iceberg-spec bucket hashing)
candidates.py   Eq. 2 scoring, partition / sort candidate generation, heuristic layout benefit
simulate.py     sampling, writer-order simulation, shadow FileSet construction, rank-space
                imputation of per-file extremes for sparse samples
replay.py       workload replay -> per-scan bytes/files read and "scans saved"
policy.py       thresholds, write intensity, Eq. 1 cost model, benefit gap
state.py        FeedbackStore (delta_K, verified flag, change count)
advisor.py      Advisor / Recommendation: stages 1-7 run once per call
ddl.py          Spark and Trino DDL
bench.py        DuckDB TPC-H generation, layout materialization, ground-truth pruning
warehouse.py    synthetic retail star schema (all common Iceberg types), backfill / batch /
                streaming ingestion, templated weighted workload
```

## Benefit units

A scan's saving is `ColProj(q) * (1 − bytes_read/table_bytes) − files_read * open_cost`, in
units of one full-table scan. Summing `weight * saving` over the workload gives "scans saved"
per window, the paper's unit. `open_cost` defaults to 2% of reading one full-size file. It
is the only penalty for small files, so over-partitioning costs something.

## Deviations from the paper

- **Partitioning.** Partition candidates must reach an average partition size of at least
  one full-size data file (configurable) and stay under `max_partitions`. Temporal columns
  get their finest valid grain and one coarser grain; low-NDV columns get identity; columns
  filtered mostly by equality get a bucket; integers with ranges get a truncate.
- **Granularity floors in the heuristic.** A layout cannot prune below `1/files`, a
  partition field cannot prune below `1/partitions`, and a k-column z-order resolves each
  column only to about `files^(-1/k)`.
- **Linear-sort heuristic.** A sort column after a range predicate on an earlier sort
  column gets no credit.
- **Column cap 3** (paper: 2, which caused 81% of its regressions).
- **Diverse verification set.** At most 3 of the top-K may share a partition spec, and the
  best single column is always verified as a plain sort, the "anchor". The backoff rewards
  extra columns, so without these rules verification sees only near-duplicates. On TPC-H the
  best lineitem layout ranked 9th by the heuristic.
- **Simplicity tie-break.** Among verified candidates within 2% of the best, choose the one
  with the fewest columns.
- **Extreme-aware sampling.** The sample always includes the files holding each filtered
  column's global min and max. Without them, an ingestion-ordered column's edge range can
  be missing from the sample entirely. Shadow files then claim to exclude values the table
  holds, and lookups appear prunable when they are not. In our tests this took R² from
  about 0.8 to 0.998. It is the paper's sampling artifact (ii).
- **One-shot by default.** Hysteresis and feedback work without state: the change count comes
  from the metadata, and the one-time verification runs whenever no `FeedbackStore` says
  otherwise.

## Validation strategy

Everything is checked against independent ground truth produced with DuckDB and pyiceberg
(`tests/test_ground_truth.py`, `tests/test_advisor.py`, `experiments/viability.py`).

## Next steps

- Real-world workloads: replayed production query logs (the retail warehouse is synthetic).
- Query latency via DuckDB's iceberg extension, beyond pruning counts.
- Multi-field partition specs; nested columns; delete files.
- Ingesting Iceberg `ScanReport` metrics as telemetry, and observed pruning for Eq. 3.
- Calibrating the cost constants on Spark and Trino.
