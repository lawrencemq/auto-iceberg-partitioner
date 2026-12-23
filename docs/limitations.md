# Limitations

- **Synthetic data only.** Both datasets are synthetic. The retail warehouse is skewed and
  type-diverse, but it is not a production query log.
- **Data skipping, not latency.** The metric is bytes and files pruned, not query latency.
  Row-group (Parquet page index) pruning inside files is not modeled.
- **Scope of the model.**
  - Top-level primitive columns only; no nested fields.
  - At most two partition fields per spec; truncate is proposed for integers only.
  - Delete files are ignored when profiling and sampling.
- **Z-order is circular in the tests.** Iceberg metadata cannot record z-order, so the DDL is
  a `rewrite_data_files` call. Z-ordered tables in the tests are written with this library's
  own z-order function, so those particular accuracy checks are partly circular.
- **Cost constants come from the paper.** Clustering ≈ 20× a read and the rewrite factor 2
  are not measured on Iceberg engines. Tune `clustering_cost_factor` for your engine.
- **Dynamic filters depend on the engine.** Spark prunes them by partition values only
  (modeled); Trino also uses file statistics. Engines that apply no runtime filters get
  no join benefit at all: set `dynamic_filter_scope="partition"` and leave join keys
  unpartitioned, or omit the dimension data.
