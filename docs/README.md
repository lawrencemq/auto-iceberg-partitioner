# Documentation

- [Why](why.md): why table layout matters, and why it is hard to choose by hand.
- [How it works](how-it-works.md): the pipeline, from SQL log to recommendation.
- [Partition specs](partitioning.md): the kinds of partition field, two-field specs and the
  file-size check, with measured results.
- [Configuration](configuration.md): inputs, outputs and `AdvisorConfig` settings.
- [Engines](engines.md): Spark (primary), DuckDB and Trino, and what Spark measurements
  taught the model about joins.
- [Outcomes](outcomes.md): results on TPC-H and a synthetic retail warehouse, measured on
  physically rewritten tables.
- [The math](math.md): benefit, cost, hysteresis, partition-first and file-size rules.
- [Testing](testing.md): how every prediction is checked against ground truth.
- [Design](design.md): mapping from the AutoLiquid paper to Iceberg, module map,
  deviations from the paper.
- [Development](development.md): running tests and experiments.
- [Limitations](limitations.md)
