"""Does skipped data turn into wall-clock time? Latency and cost calibration on Spark.

1. A time-ordered events table (the usual ingestion order), compacted, with row groups of
   about an eighth of a file.
2. The advisor, at file level and with ``row_group_pruning=True``, recommends a layout.
3. ``compare_latency``: each query timed (median of 5) on the table and on a copy moved to
   the recommendation with Spark's own DDL; bytes read measured by Spark's scans.
4. ``calibrate``: a full scan, a rewrite per layout kind and a 200-file copy, timed, give
   this engine's cost factors; the advisor is rerun with them.

Local Spark on one machine: absolute times are small and fixed costs (planning, task
launch) weigh more than on a cluster, so speedups here understate what large tables see.

Usage::

    uv run experiments/latency.py                 # writes results/latency.md, docs/img/latency.png
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import tempfile

import numpy as np
import pyarrow as pa

from auto_iceberg_partitioner import Advisor, AdvisorConfig, Layout, PartitionFieldSpec, SortSpec, TableProfile
from auto_iceberg_partitioner.engines import SparkEngine
from auto_iceberg_partitioner.latency import calibrate, compare_latency

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import GRID, SERIES, TEXT, TEXT2, _style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SQL = [
    "SELECT sum(amount) FROM events WHERE customer_id BETWEEN 1000 AND 1400",
    "SELECT count(*) FROM events WHERE customer_id = 123456",
    "SELECT sum(amount) FROM events WHERE channel = 'app' "
    "AND ts >= TIMESTAMP '2026-02-10 00:00:00' AND ts < TIMESTAMP '2026-02-17 00:00:00'",
    "SELECT count(*), max(note) FROM events WHERE ts >= TIMESTAMP '2026-03-02 00:00:00' "
    "AND ts < TIMESTAMP '2026-03-03 00:00:00'",
    "SELECT count(*) FROM events WHERE sku LIKE 'S0001%'",
    "SELECT channel, sum(amount) FROM events GROUP BY channel",
]
LABELS = ["customer range", "customer point", "channel + week", "one day", "sku prefix", "full aggregate"]


def events(n: int, seed: int = 0) -> pa.Table:
    rng = np.random.default_rng(seed)
    start = dt.datetime(2026, 1, 1)
    secs = np.sort(rng.integers(0, 90 * 86_400, n))
    words = np.array(["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"])
    return pa.table({
        "ts": pa.array((np.datetime64(start) + secs.astype("timedelta64[s]")).astype("datetime64[us]")),
        "customer_id": pa.array(rng.integers(0, 200_000, n), pa.int64()),
        "channel": pa.array(np.array(["web", "app", "store", "partner", "phone", "kiosk"])[rng.integers(0, 6, n)]),
        "sku": pa.array(np.char.add("S", np.char.zfill(rng.integers(0, 10**6, n).astype(str), 7))),
        "amount": pa.array(np.round(rng.gamma(2.0, 30.0, n), 2)),
        "note": pa.array(np.char.add(words[rng.integers(0, 8, n)], rng.integers(0, 10**9, n).astype(str))),
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=3_000_000)
    ap.add_argument("--files", type=int, default=48)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "latency.md"))
    ap.add_argument("--chart", default=os.path.join(ROOT, "docs", "img", "latency.png"))
    a = ap.parse_args()

    data = events(a.rows)
    with tempfile.TemporaryDirectory() as tmp, SparkEngine(tmp, master="local[4]") as spark:
        arrow_bytes = data.nbytes
        probe = spark.write_table("probe", [data.slice(0, 200_000)], None)
        ratio = TableProfile.from_table(probe).total_bytes / data.slice(0, 200_000).nbytes
        target = int(arrow_bytes * ratio / a.files)
        props = {"write.parquet.row-group-size-bytes": str(max(target // 8, 64 * 1024))}
        base = spark.write_table("events", [data], None, target_file_bytes=target, properties=props)
        prof = TableProfile.from_table(base)
        fb = prof.full_file_bytes(prof.rows_per_file())
        lines = [f"# Latency and cost calibration (Spark, local[4])\n",
                 f"{a.rows:,} rows, {prof.num_files} files of ~{fb / 2**20:.1f} MiB "
                 f"({prof.total_bytes / 2**20:,.0f} MiB), row groups of ~{target // 8 / 2**20:.1f} MiB. "
                 f"Medians of {a.repeats} runs after a warm-up.\n"]

        recs = {}
        for label, on in (("file level", False), ("row groups", True)):
            cfg = AdvisorConfig.scaled_to(fb, row_group_pruning=on)
            recs[label] = Advisor(base, SQL, table_name="events", dialect="spark", now_ms=0, config=cfg).recommend()
        lines.append("## Recommendations\n")
        lines.append("| model | recommendation | predicted bytes skipped | baseline |")
        lines.append("|---|---|---:|---:|")
        for label, rec in recs.items():
            lines.append(f"| {label} | `{rec.layout}` | {rec.best.replay.bytes_skipped:.1%} | "
                         f"{rec.baseline.bytes_skipped:.1%} |")
        rec = recs["row groups"]

        cmp = compare_latency(spark, "events", rec.layout, SQL, repeats=a.repeats, warmup=1, recommendation=rec)
        lines.append(f"\n## Latency: `{rec.layout}` vs ingestion order\n")
        lines.append("Bytes read: predicted by the row-group model; measured counts the files Spark's "
                     "Iceberg scans read (row groups skipped inside them are not in Spark's metrics).\n")
        lines.append(cmp.table())
        lines.append(f"\nWorkload wall-clock time saved: **{cmp.time_saved:.0%}**.\n")

        cal = calibrate(spark, "events", [Layout((PartitionFieldSpec("ts", "month"),)),
                                          Layout((), SortSpec(("customer_id",))),
                                          Layout((), SortSpec(("customer_id", "ts"), "zorder"))],
                        repeats=1, small_files=200, full_file_bytes=fb)
        lines.append("## Calibration\n")
        lines.append("```\n" + cal.describe() + "\n```\n")
        tuned = cal.apply(AdvisorConfig.scaled_to(fb, row_group_pruning=True))
        rec2 = Advisor(base, SQL, table_name="events", dialect="spark", now_ms=0, config=tuned).recommend()
        lines.append(f"With the calibrated factors the advisor recommends `{rec2.layout}` "
                     f"({rec2.best.replay.bytes_skipped:.1%} predicted bytes skipped; was `{rec.layout}`).\n")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    chart(cmp, cal, a.chart)


def chart(cmp, cal, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.6, 1]})
    y = np.arange(len(LABELS))[::-1]
    before = [t.seconds for t in cmp.before]
    after = [t.seconds for t in cmp.after]
    h = 0.38
    ax.barh(y + h / 2, before, height=h - 0.04, color=SERIES[1], label="ingestion order", linewidth=0)
    ax.barh(y - h / 2, after, height=h - 0.04, color=SERIES[0], label="recommended", linewidth=0)
    for yi, b, s in zip(y, before, cmp.speedups):
        ax.text(b * 1.02, yi + h / 2, f"{s:.1f}x", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, LABELS)
    ax.set_xlabel("median seconds")
    ax.set_xlim(0, max(before + after) * 1.18)
    ax.set_title("Query latency before and after", pad=10)
    ax.legend(loc="center right", fontsize=8.5)
    ax.grid(axis="y", visible=False)

    defaults = AdvisorConfig()
    keys = [k for k in ("partition_cost_factor", "sort_cost_factor", "clustering_cost_factor") if k in cal.factors]
    names = {"partition_cost_factor": "partition", "sort_cost_factor": "sort", "clustering_cost_factor": "z-order"}
    x = np.arange(len(keys))
    w = 0.36
    bx.bar(x - w / 2, [getattr(defaults, k) for k in keys], width=w - 0.03, color=GRID, label="default (paper)")
    bx.bar(x + w / 2, [cal.factors[k] for k in keys], width=w - 0.03, color=SERIES[0], label="measured")
    for xi, k in zip(x, keys):
        bx.text(xi + w / 2, cal.factors[k] * 1.05 + 0.1, f"{cal.factors[k]:.1f}", ha="center", fontsize=8.5, color=TEXT)
    bx.set_xticks(x, [names[k] for k in keys])
    bx.set_ylabel("cost factor (table reads)", color=TEXT2)
    bx.set_title("Rewrite cost factors", pad=10)
    bx.legend(fontsize=8.5)
    bx.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print("wrote", path)


if __name__ == "__main__":
    main()
