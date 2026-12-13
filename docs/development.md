# Development

The project is managed with [uv](https://docs.astral.sh/uv/); `uv.lock` pins every dependency.

```bash
uv sync                                         # creates .venv with the library + dev group (tests, spark, report)
uv run pytest -m 'not spark'                    # skip the PySpark tests (they need Java)
uv run experiments/spark_engine.py              # Spark join/DDL results -> experiments/results/spark.md
uv run pytest                                   # ~5 min at SF0.1; AIP_TPCH_SF=0.01 uv run pytest for faster runs
uv run experiments/report.py --sf 1             # re-runs all scenarios, writes docs/img/*.png and results/report.md
uv run experiments/report.py --charts-only      # re-render charts from results/report.json
uv run experiments/viability.py --sf 1          # per-candidate TPC-H detail
```

If DuckDB cannot download its `tpch` extension itself, for example behind an HTTPS proxy,
`bench.load_tpch_extension` downloads it with Python's `urllib`, which honours `HTTPS_PROXY`.
