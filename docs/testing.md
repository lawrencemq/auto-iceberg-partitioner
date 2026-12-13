# Testing: confirm or deny against ground truth

The test suite (`pytest`, about 5 minutes) uses DuckDB for data generation, exact counts and
join execution, and pyiceberg as the independent pruning oracle. The Spark tests
(`tests/test_spark.py`, marker `spark`) use Spark itself as the oracle; they are skipped
without pyspark or Java.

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
