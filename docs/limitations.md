# Limitations

- **Synthetic data only.** Both datasets are synthetic. The retail warehouse is skewed and
  type-diverse, but it is not a production query log.
- **Data skipping first, latency second.** The advisor scores layouts in bytes skipped.
  [Latency and cost](latency.md) checks that this turns into wall-clock time, but only on
  local Spark: fixed costs weigh more there than on a cluster, and a local disk has no
  per-file open cost, unlike object storage.
- **Row groups are opt-in.** `row_group_pruning=True` credits skipping inside files from
  Parquet footer statistics. It reads one footer per file (up to `max_footer_reads`), and
  shadow files use one row-group size for the whole table. Page indexes, dictionary and
  bloom filters are not modeled.
- **Scope of the model.**
  - Struct fields are supported by dotted path (`payload.user_id`); list and map elements are
    not. pyiceberg writes no statistics for nested fields, so on tables it wrote they prune
    through partitions only (the advisor says so). Iceberg's Spark z-order rewrite cannot
    address struct fields, so nested columns get linear sorts only.
  - Partition specs default to at most two fields (`max_partition_fields`). Three or more
    are built one field at a time and must beat every smaller spec they contain.
  - Merge-on-read: positional deletes and deletion vectors are counted per file, and
    equality deletes are matched by partition. Deleted rows are not removed from the sample.
- **Z-order is circular in the tests.** Iceberg metadata cannot record z-order, so the DDL is
  a `rewrite_data_files` call. Z-ordered tables in the pyiceberg tests are written with this
  library's own z-order function, so those particular checks are partly circular. The Spark
  tests use Spark's own z-order.
- **Cost constants come from the paper.** By default a z-order costs about 20 reads and a
  sort 10. On local Spark the measured factors were 2–3 (see [Latency and cost](latency.md)).
  `latency.calibrate` measures them for your engine and table.
- **Dynamic filters depend on the engine.** Spark prunes them by partition values only
  (modeled); Trino also uses file statistics. Engines that apply no runtime filters get
  no join benefit at all: set `dynamic_filter_scope="partition"` and leave join keys
  unpartitioned, or omit the dimension data.
