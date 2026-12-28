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
| One clustering cost `c = 20` | per kind: partition 2, linear sort 10, z-order 20 (additive) |
| Dynamic file pruning (Photon) | engine-specific: Spark prunes join keys by partition values only |
| Change count `n` | extra partition specs and sort orders in the metadata (or the `FeedbackStore`) |

## Module map

```
workload.py     SQL -> Scan(predicates, projected columns, weight); constant folding, OR envelopes,
                dynamic (semi-join) filters from dimension data
joins.py        Dimension tables: matching join keys for a dimension filter -> IN / BETWEEN
values.py       one comparable value domain per column (floats / strings)
metadata.py     TableProfile: FileSet of per-file bounds, null counts, bucket ids, delete files
                (merge-on-read); struct leaves by dotted path; history; writes
predicates.py   file-level pruning (min/max + bucket projection), row-level masks, pyiceberg exprs
selectivity.py  sigma(q, c): SampleSelectivity (exact on sample), BoundsSelectivity (manifests)
transforms.py   Iceberg partition transforms on encoded arrays (Iceberg-spec bucket hashing)
candidates.py   Eq. 2 scoring, partition / sort candidate generation, heuristic layout benefit
simulate.py     sampling, writer-order simulation, shadow FileSet construction, rank-space
                imputation of per-file extremes for sparse samples
replay.py       workload replay -> per-scan bytes/files read and "scans saved"
rowgroups.py    row-group statistics: Parquet footers for the baseline, simulated row groups
                in shadow files (opt-in row_group_pruning)
policy.py       thresholds, write intensity, Eq. 1 cost model, benefit gap
state.py        FeedbackStore (delta_K, verified flag, change count)
advisor.py      Advisor / Recommendation: stages 1-7 run once per call
ddl.py          Spark and Trino DDL; statements() for executing rendered DDL
engines/        Engine interface (write a table in a layout, run DDL, measure scan pruning):
                spark.py (primary: PySpark + Iceberg runtime, files read after runtime
                filters), duckdb.py (pyiceberg writer + planner), trino.py (client)
bench.py        DuckDB TPC-H generation, layout materialization, ground-truth pruning
                (files: pyiceberg planner; row groups: pyarrow statistics filter)
latency.py      query timing before/after a layout change; cost-factor calibration
warehouse.py    synthetic retail star schema (all common Iceberg types), backfill / batch /
                streaming ingestion, templated weighted workload
```

## Benefit units

A scan's saving is `ColProj(q) * (1 − bytes_read/table_bytes) − files_read * open_cost`, in
units of one full-table scan. Summing `weight * saving` over the workload gives "scans saved"
per window, the paper's unit. `open_cost` defaults to 2% of reading one full-size file. It
is the only penalty for small files, so over-partitioning costs something.

## Deviations from the paper

- **Partitioning, partition first.** The paper clusters; Iceberg's first tool is the
  partition spec, which is cheap to maintain (writers route rows, compaction bin-packs). Each
  kind of layout has its own maintenance cost factor and write-intensity gate, and a costlier
  kind wins only if its net gain beats the cheaper kind's by `layout_preference_margin`.
  The best partition-only candidate is always verified.
- **File-size guardrails.** Each partition field is sized with Iceberg's compaction rule
  (`SizeBasedFileRewriter`: floor plus a remainder over 75% of the target, balanced). A field
  is accepted only if ≥ 85% of bytes land in files ≥ 128 MiB and ≤ 50% of files are small.
  Temporal grains go finest-first (the two finest healthy ones are kept); identity falls back
  to bucket or truncate; bucket counts shrink and truncate widths grow until healthy.
  `AdvisorConfig.scaled_to` scales these thresholds for small test tables.
- **Engine-aware join pruning.** Spark's runtime filters on Iceberg scans evaluate each
  file's partition tuple, and Spark plans dynamic partition pruning only on partition source
  columns. On Spark (`dynamic_filter_scope="partition"`) a join-derived filter therefore
  prunes only files partitioned on that column; sort keys get no credit for joins. Verified
  against Spark in `tests/test_spark.py`.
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

Everything is checked against independent ground truth:

- pyiceberg's planner and DuckDB (`tests/test_ground_truth.py`, `tests/test_advisor.py`,
  `experiments/viability.py`);
- Spark itself (`tests/test_spark.py`, `experiments/spark_engine.py`): Spark writes the
  tables, runs the advisor's DDL and reports the files each Iceberg scan actually read after
  runtime filtering.

## Next steps

- Real-world workloads: replayed production query logs (the retail warehouse is synthetic).
- Query latency via DuckDB's iceberg extension, beyond pruning counts.
- Partition specs of three or more fields; nested columns; delete files.
- Ingesting Iceberg `ScanReport` metrics as telemetry, and observed pruning for Eq. 3.
- Calibrating the cost constants on Spark and Trino.
- Running the Trino engine in CI (it is written against the client API but untested here).
