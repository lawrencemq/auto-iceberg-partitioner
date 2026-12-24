# Spark engine results

500,000 sales rows; Spark target file size 400,000 bytes.

## Static filters

Spark read exactly the files pyiceberg's planner kept for 42 of 42 queries (partition by [day(event_ts)] sort by [store_id]).

## Star joins: fact-table bytes skipped

| layout | Spark measured | replay, scope=partition | replay, scope=stats |
|---|---:|---:|---:|
| `partition by [-] sort by [-]` | 0.0% | 0.0% | 0.0% |
| `partition by [sold_date_sk] sort by [-]` | 44.3% | 44.3% | 44.3% |
| `partition by [sold_date_sk] sort by [item_sk]` | 44.3% | 44.3% | 66.2% |
| `partition by [-] sort by [sold_date_sk]` | 0.0% | 0.0% | 44.3% |
| `partition by [-] sort by [zorder(sold_date_sk, item_sk)]` | 0.0% | 0.0% | 65.3% |
| `partition by [truncate(7, sold_date_sk), bucket(8, item_sk)] sort by [-]` | 35.7% | 35.7% | 35.7% |

## Advisor on Spark (dialect="spark")

| workload | recommendation | predicted | Spark measured |
|---|---|---:|---:|
| star joins | `partition by [sold_date_sk] sort by [-]` | 44.3% | 44.3% |
| two-column filters | `partition by [day(event_date), channel] sort by [-]` | 97.0% | 97.0% |
| full mix | `partition by [sold_date_sk] sort by [-]` | 90.6% | 90.6% |
