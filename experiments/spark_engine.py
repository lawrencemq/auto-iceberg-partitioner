"""Spark (the primary engine) end to end on the retail warehouse.

1. Static filters: on a Spark-written table, Spark's Iceberg scans read exactly the files
   pyiceberg's planner keeps.
2. Star joins: per layout, the fact-table bytes Spark reads for the join queries, against
   the advisor's replay with ``dynamic_filter_scope="partition"`` (Spark) and ``"stats"``
   (Trino, pyiceberg's planner).
3. The advisor with ``dialect="spark"``: recommendation, Spark DDL, then the Spark-measured
   result vs. the prediction.

Usage::

    uv run experiments/spark_engine.py            # writes results/spark.md
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile

import numpy as np
import sqlglot

from auto_iceberg_partitioner import Advisor, AdvisorConfig, Layout, PartitionFieldSpec, SortSpec, TableProfile, Workload
from auto_iceberg_partitioner import bench
from auto_iceberg_partitioner import warehouse as W
from auto_iceberg_partitioner.engines import SparkEngine
from auto_iceberg_partitioner.replay import replay

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import SERIES, TEXT, _style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
JOINS = ("date_join", "item_join", "vip_semijoin")


def to_spark(sql: str) -> str:
    return sqlglot.transpile(sql, read="duckdb", write="spark")[0]


def skipped(wl: Workload, fractions) -> float:
    w = np.array([s.weight for s in wl.scans])
    return float((w * (1 - np.asarray(fractions))).sum() / w.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=500_000)
    ap.add_argument("--target-file-bytes", type=int, default=400_000)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "spark.md"))
    a = ap.parse_args()

    wh = W.generate(rows=a.rows, days=60, seed=0)
    dims = W.dimension_objects(wh)
    queries = [(n, to_spark(q), w) for n, q, w in W.templated(wh) if "local_time" not in q]
    joins = [(q, w) for n, q, w in queries if n in JOINS]
    lines = [f"# Spark engine results\n\n{a.rows:,} sales rows; Spark target file size "
             f"{a.target_file_bytes:,} bytes.\n"]

    with SparkEngine(tempfile.mkdtemp(prefix="aip-spark-")) as spark:
        for name, data in wh.dimensions.items():
            spark.register(name, data)

        # 1. static pruning parity
        layout = Layout((PartitionFieldSpec("event_ts", "day"),), SortSpec(("store_id",)))
        t = spark.write_table("sales", wh.batches("backfill"), layout, target_file_bytes=a.target_file_bytes)
        same = total = 0
        for n, q, _ in queries:
            wl = Workload.from_sql([q], "sales", t.schema(), dialect="spark")
            if len(wl) != 1 or wl.scans[0].dynamic_columns:
                continue
            m = spark.scan_metrics(q, "sales")
            truth = bench.measure_pruning(t, wl)
            total += 1
            same += m.files_read == int(truth.files_read[0])
        lines.append(f"## Static filters\n\nSpark read exactly the files pyiceberg's planner kept for "
                     f"{same} of {total} queries ({layout}).\n")
        print(lines[-1], flush=True)

        # 2. joins per layout
        join_rows = []
        lines += ["## Star joins: fact-table bytes skipped\n",
                  "| layout | Spark measured | replay, scope=partition | replay, scope=stats |",
                  "|---|---:|---:|---:|"]
        for layout in (
            Layout(),
            Layout((PartitionFieldSpec("sold_date_sk"),)),
            Layout((PartitionFieldSpec("sold_date_sk"),), SortSpec(("item_sk",))),
            Layout(sort=SortSpec(("sold_date_sk",))),
            Layout(sort=SortSpec(("sold_date_sk", "item_sk"), "zorder")),
            Layout((PartitionFieldSpec("sold_date_sk", "truncate[7]"), PartitionFieldSpec("item_sk", "bucket[8]"))),
        ):
            t = spark.write_table("sales", wh.batches("backfill"), layout, target_file_bytes=a.target_file_bytes)
            prof = TableProfile.from_table(t)
            wl = Workload.from_sql(joins, "sales", t.schema(), dialect="spark", dimensions=dims)
            measured = [spark.scan_metrics(q, "sales").bytes_fraction for q, _ in joins]
            ones = np.ones(len(wl))
            part = replay(wl, prof.files, ones, 0.0, "partition").bytes_fraction
            stats = replay(wl, prof.files, ones, 0.0, "stats").bytes_fraction
            join_rows.append((str(layout), skipped(wl, measured), skipped(wl, part), skipped(wl, stats)))
            lines.append(f"| `{layout}` | {skipped(wl, measured):.1%} | {skipped(wl, part):.1%} | "
                         f"{skipped(wl, stats):.1%} |")
            print(lines[-1], flush=True)

        # 3. advisor round trip on Spark
        lines += ["", "## Advisor on Spark (dialect=\"spark\")\n",
                  "| workload | recommendation | predicted | Spark measured |", "|---|---|---:|---:|"]
        two = [(q, w) for n, q, w in queries if n in ("daily_channel", "store_day")]
        for label, sql in (("star joins", joins), ("two-column filters", two),
                           ("full mix", [(q, w) for _, q, w in queries])):
            t = spark.write_table("sales", wh.batches("backfill"), None, target_file_bytes=a.target_file_bytes)
            prof = TableProfile.from_table(t)
            cfg = AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()))
            rec = Advisor(t, sql, table_name="sales", dialect="spark", now_ms=0, dimensions=dims,
                          config=cfg).recommend()
            print(rec.explain(), flush=True)
            if rec.action != "change":
                lines.append(f"| {label} | {rec.action} | - | - |")
                continue
            spark.execute(rec.to_sql("spark", spark.qualified("sales")))
            spark.compact("sales", rec.layout)
            after = spark.load_table("sales")
            wl = Workload.from_sql(sql, "sales", after.schema(), dialect="spark", dimensions=dims)
            got = skipped(wl, [spark.scan_metrics(q, "sales").bytes_fraction for q, _ in sql])
            lines.append(f"| {label} | `{rec.layout}` | {rec.best.replay.bytes_skipped:.1%} | {got:.1%} |")
            print(lines[-1], flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    chart_joins(plt, join_rows, os.path.join(HERE, "..", "docs", "img", "spark_joins.png"))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {a.out}")


def _short(layout: str) -> str:
    """'partition by [a] sort by [b]' -> 'partition a, sort b' for chart labels."""
    import re

    part, sort = re.match(r"partition by \[(.*)\] sort by \[(.*)\]", layout).groups()
    bits = ([f"partition {part}"] if part != "-" else []) + ([f"sort {sort}"] if sort != "-" else [])
    return ", ".join(bits) or "no layout"


def chart_joins(plt, rows, path):
    """Per layout: fact bytes Spark skipped on the star joins, against both replay modes."""
    fig, ax = plt.subplots(figsize=(9, 0.72 * len(rows) + 1.6))
    h = 0.26
    y = np.arange(len(rows))[::-1]
    series = [("Spark, measured", 1), ("Predicted: partition values only (Spark)", 2),
              ("Predicted: file statistics (Trino)", 3)]
    for k, (label, col) in enumerate(series):
        vals = [r[col] for r in rows]
        ax.barh(y + (1 - k) * h, vals, height=h - 0.04, color=SERIES[k], linewidth=0, label=label)
        if k == 0:
            for yi, v in zip(y, vals):
                ax.text(v + 0.008, yi + h, f"{v:.0%}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [_short(r[0]) for r in rows], fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Fact-table bytes skipped on star-join queries (higher is better)")
    ax.set_title("Spark prunes joins by partition values only", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.12), ncol=3, fontsize=8.5,
              handlelength=1.4, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
