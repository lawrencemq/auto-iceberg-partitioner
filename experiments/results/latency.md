# Latency and cost calibration (Spark, local[4])

3,000,000 rows, 55 files of ~1.1 MiB (57 MiB), row groups of ~0.1 MiB. Medians of 5 runs after a warm-up.

## Recommendations

| model | recommendation | predicted bytes skipped | baseline |
|---|---|---:|---:|
| file level | `partition by [-] sort by [-]` | 31.2% | 30.6% |
| row groups | `partition by [day(ts)] sort by [zorder(customer_id, sku)]` | 65.6% | 32.0% |

## Latency: `partition by [day(ts)] sort by [zorder(customer_id, sku)]` vs ingestion order

Bytes read: predicted by the row-group model; measured counts the files Spark's Iceberg scans read (row groups skipped inside them are not in Spark's metrics).

| query | before s | after s | speedup | bytes read (predicted) | bytes read (measured) |
|---|---:|---:|---:|---:|---:|
| `SELECT sum(amount) FROM events WHERE customer_id BETWEEN 1000 AND 1400` | 1.273 | 0.763 | 1.7x | 27.6% | 100.0% |
| `SELECT count(*) FROM events WHERE customer_id = 123456` | 0.857 | 0.667 | 1.3x | 34.2% | 100.0% |
| `SELECT sum(amount) FROM events WHERE channel = 'app' AND ts >= TIME...` | 0.208 | 0.132 | 1.6x | 7.8% | 7.8% |
| `SELECT count(*), max(note) FROM events WHERE ts >= TIMESTAMP '2026-...` | 0.175 | 0.094 | 1.9x | 1.1% | 1.1% |
| `SELECT count(*) FROM events WHERE sku LIKE 'S0001%'` | 0.827 | 0.484 | 1.7x | 35.7% | 71.2% |
| `SELECT channel, sum(amount) FROM events GROUP BY channel` | 1.214 | 1.003 | 1.2x | 100.0% | 100.0% |
| **workload** | 4.555 | 3.144 | 1.4x | | |

Workload wall-clock time saved: **31%**.

## Calibration

```
spark: full scan of 57.3 MiB in 1.13 s
  rewrite as partition: 5.45 s = 4.8 scans
  rewrite as sort: 4.96 s = 4.4 scans
  rewrite as zorder: 6.88 s = 6.1 scans
  partition_cost_factor = 2.42 (default 2)
  sort_cost_factor = 2.2 (default 10)
  clustering_cost_factor = 3.06 (default 20)
  file_open_cost = 0 (default 0.02)
```

With the calibrated factors the advisor recommends `partition by [day(ts)] sort by [zorder(customer_id, sku)]` (65.6% predicted bytes skipped; was `partition by [day(ts)] sort by [zorder(customer_id, sku)]`).

