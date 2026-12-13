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

## Continuous integration

`.github/workflows/tests.yml` runs on every pull request and on pushes to `main`:

- **test**: the full suite except the Spark tests, on Python 3.11, 3.12, 3.13 and 3.14,
  installed from `uv.lock` (`uv sync --locked`).
- **spark**: `tests/test_spark.py` on Python 3.13 with Java 17. The Iceberg runtime jar
  is cached between runs.

Python 3.10 is not supported: it reached end of life in October 2026, and current numpy,
pyarrow and duckdb releases require 3.11 or newer.
