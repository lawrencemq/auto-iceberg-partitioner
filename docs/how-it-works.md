# How it works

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
   selectivity. Candidates are partition specs of one or two fields, each sized against the
   table's file-size rules ([Partition specs](partitioning.md)), combined with linear and
   z-order sorts of up to `max_key_columns` columns.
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
