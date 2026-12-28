# Partition specs

The advisor proposes Iceberg partition specs of one or two fields. Every spec must pass a
file-size check before it is considered, and a two-field spec must beat each of its fields
on its own.

## How candidate specs are built

```mermaid
flowchart TD
    W[Filtered columns<br/>top 5 by frequency × selectivity] --> K{Column type and<br/>how queries filter it}
    K -->|date / timestamp| T[Time grains<br/>hour → day → month → year]
    K -->|few distinct values| I[Identity<br/>one partition per value]
    K -->|mostly = / IN| B[Bucket<br/>1024 → 256 → … buckets]
    K -->|integer ranges| R[Truncate<br/>width ≈ one target file]
    T --> S1{File-size check<br/>one field}
    I --> S1
    B --> S1
    R --> S1
    S1 -->|fails| X1[Rejected<br/>reason in explain]
    S1 -->|passes| A[Single-field specs]
    A --> P[Pair two columns' healthy fields<br/>temporal field first]
    P --> S2{File-size check<br/>joint partitions}
    S2 -->|too fine| C[Coarsen a field<br/>day → month, fewer buckets, wider ranges]
    C --> S2
    S2 -->|passes and splits finer<br/>than either field alone| D[Two-field specs]
    A --> V[Shadow verification<br/>with sorts, on a sample]
    D --> V
    V --> E{Partition first:<br/>simplest within 2%}
```

## The four kinds of field

| kind | example | proposed when | prunes |
|---|---|---|---|
| **Time** | `day(event_ts)`, `month(order_date)` | the column is a date or timestamp | ranges and equality |
| **Identity** | `channel`, `country` | few distinct values: each holds at least one full file | equality and ranges |
| **Bucket** | `bucket(256, customer_id)` | many values, mostly looked up with `=` or `IN` | only `=` and `IN` |
| **Truncate** | `truncate(10000, store_id)`, `truncate(2, sku)`, `truncate(5000, price)` | an integer, string or decimal column filtered by ranges or prefixes | ranges, prefixes (`LIKE 'AB%'`) and equality |

The finest grain whose files pass the check is kept, plus one coarser grain to compare.
Strings are truncated to a prefix of 8, 6, 4, 3, 2 or 1 characters; decimals by a width
counted in the unscaled value, as Iceberg defines it (`truncate(5000, price)` on a
`decimal(12, 2)` makes buckets 50.00 wide).

Struct fields partition like top-level columns: `day(payload.ts)` is a valid field, and
filters such as `e.payload.geo.city = 'sf'` resolve to the dotted path.

## Two-field specs

Queries often filter two columns together: a week of dates *and* a channel, or one store *on*
one day. Partitioning on both lets the engine skip files on either filter.

- **Only healthy fields are paired.** A second field only splits partitions further, so a
  field that already fails the file-size check alone (say `hour(event_ts)`) is never paired.
- **Sized on the joint distribution.** The pair's partition sizes come from the sample's
  combined values, not the product of the two counts. Correlated columns make fewer, larger
  partitions; skew (a channel with 5% of the rows) makes small ones, and the check sees both.
- **Coarsened until healthy.** When `day × store_id` would leave 3,000 partitions of tiny
  files, the advisor tries `month × store_id` before giving up. The finest rejected pair is
  listed in `explain()`.
- **Must split finer than either field.** `year(event_date), store_id` over a single year is
  just `store_id`: such pairs are dropped.
- **Must earn its keep.** Each two-field spec is verified alongside its fields alone. When
  one field gets within 2% of the pair (`simplicity_tolerance`), the single field wins.

Measured on physically rewritten tables (`experiments/multi_field.py`,
[full results](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/experiments/results/multi_field.md)):

![Two partition fields vs. one, measured](img/multi_field.png)

- **Week + channel**: `day(event_date), channel` skips 96.5%, against 88.3% for the day alone.
- **Store on one day**: `month(event_date), store_id` skips 99.0%, but `store_id` alone already
  skips 98.0%. The advisor recommends `store_id`: one field, fewer partitions, almost the same
  pruning.
- The black tick is the advisor's prediction before rewriting anything; it lands on the
  measured value in every case.

## Three or more fields

With `max_partition_fields=3` (or more), each accepted two-field spec is extended by one
more field from the remaining columns. The extension is the finest of that column's healthy
fields that keeps the joint partitions healthy, and it must split the parent's partitions
further. Every smaller spec it contains is verified as well, and the simplicity rule applies
to all of them: a third field must add more than 2% on top of the best pair.

On a table with late-arriving data (ingestion order says nothing about the date), filtered
on a date range, two regions and one tier: `month(d), tier, region` skips 98.3%, the best
pair 94.9% (`tests/test_multi_field.py::test_three_field_specs_when_allowed`). When rows
arrive in date order, file statistics already prune the date, the third field adds under
2%, and the advisor stays at two.

## The file-size check

Each spec is sized the way Iceberg's `rewrite_data_files` would lay it out: every partition
becomes `floor(bytes / target)` files, plus one if the remainder is over 75% of the target. A
spec is kept only if:

- at least **85%** of bytes sit in files of **128 MiB** or more (`min_healthy_bytes_share`);
- at most **50%** of files are smaller (`max_small_file_share`);
- it has at most **10,000** partitions (`max_partitions`).

![File-size check for the store/day workload](img/partition_sizing.png)

A table smaller than two 128 MiB files is not partitioned at all. All rejected specs, single
or paired, are in `rec.rejected_partitions`; the ones that passed, with their sizing, are in
`rec.partition_specs`.

## On Spark

Spark prunes join filters by partition values only (see [Engines](engines.md)). A two-field
spec helps joins on either field, and a sort on a join key helps none. The advisor's first
pass knows this under `dialect="spark"`, so it does not rank sorts on join keys above
partitioning them.

## Settings

| setting | default | what it controls |
|---|---|---|
| `max_partition_fields` | 2 | 1 turns two-field specs off; 3 or more allows longer specs |
| `max_multi_field_specs` | 6 | multi-field specs considered, across all column pairs (and as many again per extra field) |
| `pairs_per_column_pair` | 2 | finest healthy combinations kept per column pair |
| `simplicity_tolerance` | 0.02 | how close a simpler layout must come to win |
