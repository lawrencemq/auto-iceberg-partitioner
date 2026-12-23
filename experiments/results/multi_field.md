# Multi-field partition specs

200,000 sales rows over 60 days; file-size thresholds scaled to the test table (a 2,000-row file stands for 512 MiB).

| workload | recommended | best two-field spec | each field alone (measured) | pair predicted | pair measured |
|---|---|---|---|---:|---:|
| week + channel | `day(event_date), channel` | `day(event_date), channel` | `day(event_date)` 88.3%; `channel` 69.8% | 96.5% | 96.5% |
| store on one day | `store_id` | `month(event_date), store_id` | `month(event_date)` 48.3%; `store_id` 98.0% | 99.0% | 99.0% |
| both, mixed | `day(event_date), channel` | `day(event_date), channel` | `day(event_date)` 90.8%; `channel` 52.4% | 96.9% | 97.0% |

## File-size check, store on one day

| partition spec | partitions | median file | bytes in healthy files | verdict |
|---|---:|---:|---:|---|
| `day(event_date)` | 60 | 100.1 KiB | 100% | kept |
| `month(event_date)` | 3 | 111.9 KiB | 100% | kept |
| `store_id` | 50 | 119.5 KiB | 100% | kept |
| `month(event_date), store_id` | 150 | 111.5 KiB | 98% | kept |
| `day(event_date), store_id` | 3,000 | 4.0 KiB | 0% | rejected |
