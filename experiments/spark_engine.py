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
import tempfile

import numpy as np
import sqlglot

from auto_iceberg_partitioner import Advisor, AdvisorConfig, Layout, PartitionFieldSpec, SortSpec, TableProfile, Workload
from auto_iceberg_partitioner import bench
from auto_iceberg_partitioner import warehouse as W
from auto_iceberg_partitioner.engines import SparkEngine
from auto_iceberg_partitioner.replay import replay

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
        lines += ["## Star joins: fact-table bytes skipped\n",
                  "| layout | Spark measured | replay, scope=partition | replay, scope=stats |",
                  "|---|---:|---:|---:|"]
        for layout in (
            Layout(),
            Layout((PartitionFieldSpec("sold_date_sk"),)),
            Layout((PartitionFieldSpec("sold_date_sk"),), SortSpec(("item_sk",))),
            Layout(sort=SortSpec(("sold_date_sk",))),
            Layout(sort=SortSpec(("sold_date_sk", "item_sk"), "zorder")),
        ):
            t = spark.write_table("sales", wh.batches("backfill"), layout, target_file_bytes=a.target_file_bytes)
            prof = TableProfile.from_table(t)
            wl = Workload.from_sql(joins, "sales", t.schema(), dialect="spark", dimensions=dims)
            measured = [spark.scan_metrics(q, "sales").bytes_fraction for q, _ in joins]
            ones = np.ones(len(wl))
            part = replay(wl, prof.files, ones, 0.0, "partition").bytes_fraction
            stats = replay(wl, prof.files, ones, 0.0, "stats").bytes_fraction
            lines.append(f"| `{layout}` | {skipped(wl, measured):.1%} | {skipped(wl, part):.1%} | "
                         f"{skipped(wl, stats):.1%} |")
            print(lines[-1], flush=True)

        # 3. advisor round trip on Spark
        lines += ["", "## Advisor on Spark (dialect=\"spark\")\n",
                  "| workload | recommendation | predicted | Spark measured |", "|---|---|---:|---:|"]
        for label, sql in (("star joins", joins), ("full mix", [(q, w) for _, q, w in queries])):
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

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
