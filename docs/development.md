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
uv run experiments/multi_field.py               # two-field specs -> docs/img/multi_field.png
uv run experiments/latency.py                   # Spark latency + cost calibration -> docs/img/latency.png (~5 min)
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

## Documentation site

`mkdocs.yml` builds `docs/` into the site at
<https://lawrencemq.github.io/auto-iceberg-partitioner/>, with Material for MkDocs.
`.github/workflows/docs.yml` builds it with `--strict` on pull requests that touch the docs
and deploys it to GitHub Pages on every push to `main`. To preview locally:

```bash
uv run --group docs mkdocs serve   # http://127.0.0.1:8000, reloads on save
```

Links to files outside `docs/` (experiments, the changelog) must be full GitHub URLs, so
they work both on GitHub and on the site. A broken link fails the strict build.

## Releasing to PyPI

`.github/workflows/publish.yml` publishes with PyPI
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/): GitHub Actions proves its
identity to PyPI directly, so no API token is stored anywhere.

One-time setup:

1. On PyPI, under *Your projects → Publishing → Add a new pending publisher*: project
   `auto-iceberg-partitioner`, owner `lawrencemq`, repository `auto-iceberg-partitioner`,
   workflow `publish.yml`, environment `pypi`.
2. For dry runs, do the same on [TestPyPI](https://test.pypi.org) with environment `testpypi`.
3. In GitHub, under *Settings → Environments*, create `pypi` and `testpypi`. Adding yourself
   as a required reviewer on `pypi` makes every release wait for your approval.

Each release:

1. Bump the version (`uv version X.Y.Z`, which updates `pyproject.toml` and `uv.lock`, plus
   `__version__` in `src/auto_iceberg_partitioner/__init__.py`), add a `## [X.Y.Z]` section to
   `CHANGELOG.md`, and merge to `main`.
2. Optional dry run: *Actions → publish → Run workflow* publishes to TestPyPI; then
   `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ auto-iceberg-partitioner`.
3. Tag the merged commit and push the tag:

   ```bash
   git switch main && git pull
   git tag vX.Y.Z && git push origin vX.Y.Z
   ```

   The tag push runs `publish.yml`, which stops before publishing anything if:
   - the tag does not match the package version;
   - the tagged commit is not on `main`;
   - `CHANGELOG.md` has no section for the version;
   - the test suite (`tests.yml`, Spark included) fails.

   Then it builds, runs `twine check`, smoke-tests the wheel and publishes to PyPI. Last, it
   creates the GitHub release, with the changelog section as notes and the wheel and sdist
   attached. A tag with letters in its version (`v0.3.0rc1`) becomes a pre-release.

A wrong tag can be deleted (`git push --delete origin vX.Y.Z`) as long as the workflow
failed before publishing.

A version can be uploaded to PyPI only once, even if it is later deleted.
