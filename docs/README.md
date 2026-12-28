# auto-iceberg-partitioner

**Recommends how to partition and cluster Apache Iceberg tables, from the queries that
actually run against them.** Give it a log of SQL queries and the table's Iceberg metadata.
It returns a partition spec and sort order (linear or z-order), the expected share of data
each query skips, and the `ALTER TABLE` statements to apply it on Spark or Trino. Every
candidate is checked on a sample and replayed against real file statistics before it is
recommended. It follows the AutoLiquid approach (PVLDB 19, 2026).

```bash
pip install auto-iceberg-partitioner
```

[Quick start](https://github.com/lawrencemq/auto-iceberg-partitioner#quick-start) ·
[PyPI](https://pypi.org/project/auto-iceberg-partitioner/) ·
[Changelog](https://github.com/lawrencemq/auto-iceberg-partitioner/blob/main/CHANGELOG.md)

## Documentation

- [Why](why.md): why table layout matters, and why it is hard to choose by hand.
- [How it works](how-it-works.md): the pipeline, from SQL log to recommendation.
- [Partition specs](partitioning.md): the kinds of partition field, two-field specs and the
  file-size check, with measured results.
- [Configuration](configuration.md): inputs, outputs and `AdvisorConfig` settings.
- [Engines](engines.md): Spark (primary), DuckDB and Trino, and what Spark measurements
  taught the model about joins.
- [Outcomes](outcomes.md): results on TPC-H and a synthetic retail warehouse, measured on
  physically rewritten tables.
- [Latency and cost](latency.md): row-group pruning, wall-clock time before and after, and
  measuring the cost factors on your engine.
- [The math](math.md): benefit, cost, hysteresis, partition-first and file-size rules.
- [Testing](testing.md): how every prediction is checked against ground truth.
- [Design](design.md): mapping from the AutoLiquid paper to Iceberg, module map,
  deviations from the paper.
- [Development](development.md): running tests and experiments.
- [Limitations](limitations.md)
