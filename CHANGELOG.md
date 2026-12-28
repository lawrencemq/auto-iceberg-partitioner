# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/) (before 1.0, minor versions may change behavior).

## [0.2.0] - 2026-12-28

### Added

- **Multi-field partition specs** (#4):
  - Up to `max_partition_fields` fields (default 2; 3 or more allowed since #5), for
    example `day(event_date), channel`.
  - Specs are sized on the sample's joint distribution and coarsened until they pass the
    file-size check.
  - A spec must split partitions finer than its fields alone, and must beat every smaller
    spec it contains by `simplicity_tolerance`.
  - `Recommendation.partition_specs` lists the specs that passed, with their sizing.
- **Partition specs of three or more fields** (#5), built one field at a time.
- **`truncate` partitions on strings and decimals** (#5):
  - Strings by prefix (`truncate(2, sku)` for `LIKE 'AB%'`).
  - Decimals by a width on the unscaled value.
- **Nested (struct) columns** (#5):
  - Filters, projections, partitions and sorts by dotted path (`payload.user_id`), with or
    without a table alias.
  - A note flags filtered columns that have no file statistics.
- **Merge-on-read tables** (#5):
  - Positional deletes, deletion vectors and equality deletes are profiled per file.
  - Scans are charged for the delete files they read, and the advisor notes the overhead.
- **Row-group pruning model** (#5), opt-in with `AdvisorConfig(row_group_pruning=True)`:
  - Parquet footer statistics for the baseline, and simulated row groups in shadow files.
  - New settings `max_footer_reads` and `rows_per_row_group`.
  - `bench.measure_row_groups` gives an independent ground truth from pyarrow's statistics
    filter.
- **Latency and cost calibration** (#5): `latency.time_queries`, `latency.compare_latency`
  and `latency.calibrate`, which measures `partition_cost_factor`, `sort_cost_factor`,
  `clustering_cost_factor` and `file_open_cost` on an engine. `Calibration.apply(config)`
  returns a config with the measured factors.
- **Engine methods** (#5):
  - All engines: `run_query` and `full_scan`.
  - Spark: `copy_table`.
  - DuckDB: `row_groups_scanned`, timed over `iceberg_scan`.
  - `SparkEngine.write_table(properties=...)` sets table properties.
- **Docs:** `docs/partitioning.md` and `docs/latency.md`, with charts.
- **Python 3.15 in the CI test matrix** (#6). It is still a pre-release, so there is no
  classifier yet.
- **Dependabot** for `uv` and GitHub Actions (#7).

### Changed

- **Join pruning on Spark** (`dynamic_filter_scope="partition"`): runtime filters are now
  tested against each file's partition value (the transformed bound, or the bucket id),
  not its min/max.
- **Verification covers simpler layouts:**
  - Each verified partition+sort is also verified as its partition alone.
  - Each multi-field spec is verified alongside every smaller spec it contains.
  - The simplicity rule can therefore pick fewer fields or no sort when they skip almost
    as much. Recommendations can differ from 0.1.0 on the same inputs.
- **Ties** between candidates go to the simpler layout (lower maintenance rank, fewer
  partition fields, fewer columns).
- **Merge-on-read sizes:** table bytes and rows are reported after deletes (live data).
- **Dependencies** (#9–#11, #12):
  - The development lock now uses pyarrow 27.
  - CI actions were bumped to their current majors.
  - `pyspark` stays below 4.2 in the `spark` extra, because Iceberg publishes no Spark
    runtime for 4.2 or later yet.
  - The Spark CI job now fails, rather than skipping, when Spark with Iceberg cannot start.
- **Releases are published by pushing a `vX.Y.Z` tag** (#13). The publish workflow:
  - checks the tag against the version, `main` and `CHANGELOG.md`;
  - runs the test suite;
  - publishes to PyPI and creates the GitHub release with the changelog section as notes.

## [0.1.0] - 2026-12-22

First release: the partition-first Iceberg layout advisor.

- Recommends partitioning and clustering from SQL queries and Iceberg metadata, following
  the AutoLiquid paper.
- Includes file-size guardrails, Spark as the primary engine (DuckDB and Trino secondary),
  and Spark and Trino DDL.

[0.2.0]: https://github.com/lawrencemq/auto-iceberg-partitioner/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/lawrencemq/auto-iceberg-partitioner/releases/tag/v0.1.0
