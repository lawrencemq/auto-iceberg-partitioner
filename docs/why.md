# Why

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
