"""Multi-field partition specs on the retail warehouse (DuckDB + pyiceberg).

For workloads whose queries filter two columns together, compares the recommended two-field
spec with each of its fields on its own, all physically written and measured, and shows how
the file-size check decides which grains survive.

Outputs ``results/multi_field.md`` and two charts in ``docs/img``:

* ``multi_field.png``: bytes skipped, measured, for the best two-field spec and each of its
  fields alone, with the advisor's prediction for the pair and its pick marked;
* ``partition_sizing.png``: every partition spec the advisor sized for the store/day workload,
  with the share of bytes that would sit in healthy files, against the 85% bar.

Usage::

    uv run experiments/multi_field.py
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile

import numpy as np

from auto_iceberg_partitioner import Advisor, AdvisorConfig, Layout, TableProfile, Workload, bench
from auto_iceberg_partitioner import warehouse as W
from auto_iceberg_partitioner.candidates import spec_str

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from report import SERIES, TEXT, TEXT2, _style  # noqa: E402

ROWS_PER_FILE = 2_000
WORKLOADS = [
    ("week + channel", ("daily_channel",)),
    ("store on one day", ("store_day",)),
    ("both, mixed", ("daily_channel", "store_day")),
]


def measured(table, sql, dims) -> float:
    wl = Workload.from_sql(sql, "sales", table.schema(), dialect="duckdb", dimensions=dims)
    truth = bench.measure_pruning(table, wl)
    w = np.array([s.weight for s in wl.scans])
    return float((w * (1 - truth.bytes_fraction)).sum() / w.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "multi_field.md"))
    ap.add_argument("--img", default=os.path.join(HERE, "..", "docs", "img"))
    a = ap.parse_args()

    wh = W.generate(rows=a.rows, days=60, seed=0)
    dims = W.dimension_objects(wh)
    cat = bench.sql_catalog(tempfile.mkdtemp(prefix="aip-mf-"))
    base = bench.write_table(cat, "bench.sales", wh.batches("backfill"), None, rows_per_file=ROWS_PER_FILE)
    prof = TableProfile.from_table(base)
    cfg = AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()))

    lines = ["# Multi-field partition specs\n",
             f"{a.rows:,} sales rows over 60 days; file-size thresholds scaled to the test table "
             "(a 2,000-row file stands for 512 MiB).\n",
             "| workload | recommended | best two-field spec | each field alone (measured) | pair predicted | pair measured |",
             "|---|---|---|---|---:|---:|"]
    rows = []
    sizing_rec = None
    for i, (label, names) in enumerate(WORKLOADS):
        sql = [(q, w) for n, q, w in W.templated(wh) if n in names]
        rec = Advisor(base, sql, table_name="sales", dialect="duckdb", now_ms=0, dimensions=dims,
                      config=cfg).recommend()
        print(rec.explain(top=6), flush=True)
        if names == ("store_day",):
            sizing_rec = rec
        # the best verified two-field spec, recommended or not, against each of its fields
        pairs = [c for c in rec.candidates if len(c.layout.partition) == 2 and c.layout.sort is None
                 and c.verified is not None]
        pair = max(pairs, key=lambda c: c.verified)
        phys = bench.write_table(cat, f"bench.pair{i}", wh.batches("backfill"), pair.layout,
                                 rows_per_file=ROWS_PER_FILE)
        alone = {}
        for j, pf in enumerate(pair.layout.partition):
            t = bench.write_table(cat, f"bench.alone{i}_{j}", wh.batches("backfill"), Layout((pf,)),
                                  rows_per_file=ROWS_PER_FILE)
            alone[str(pf)] = measured(t, sql, dims)
        got = measured(phys, sql, dims)
        chosen = spec_str(rec.layout.partition)
        rows.append((label, alone, pair.replay.bytes_skipped, got, chosen))
        alone_txt = "; ".join(f"`{k}` {v:.1%}" for k, v in alone.items())
        lines.append(f"| {label} | `{chosen}` | `{spec_str(pair.layout.partition)}` | {alone_txt} | "
                     f"{pair.replay.bytes_skipped:.1%} | {got:.1%} |")
        print(lines[-1], flush=True)

    lines += ["", "## File-size check, store on one day\n",
              "| partition spec | partitions | median file | bytes in healthy files | verdict |",
              "|---|---:|---:|---:|---|"]
    sized = _sized_specs(sizing_rec)
    for spec, s, ok in sized:
        lines.append(f"| `{spec}` | {s.partitions:,.0f} | {s.median_file_bytes / 1024:,.1f} KiB | "
                     f"{s.healthy_bytes_share:.0%} | {'kept' if ok else 'rejected'} |")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {a.out}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    os.makedirs(a.img, exist_ok=True)
    chart_pairs(plt, rows, os.path.join(a.img, "multi_field.png"))
    chart_sizing(plt, sized, cfg.min_healthy_bytes_share, os.path.join(a.img, "partition_sizing.png"))


def _sized_specs(rec):
    """(spec, sizing, kept) for every partition spec the advisor sized: single fields first."""
    out = [(p.key, p.sizing, True) for p in rec.partition_specs]
    out += [(r.field, r.sizing, False) for r in rec.rejected_partitions]
    out.sort(key=lambda x: (len(x[0].split(", ")), -x[1].healthy_bytes_share, x[0]))
    return out


def chart_pairs(plt, rows, path):
    """Per workload: each partition field alone vs the two-field spec (measured), with the
    prediction for the pair as a tick."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    h = 0.27
    x0 = 0.4
    y = np.arange(len(rows))[::-1]
    labels = ["Field 1 alone", "Field 2 alone", "Both fields"]
    for yi, (label, alone, pred, got, chosen) in zip(y, rows):
        vals = list(alone.values()) + [got]
        names = list(alone.keys()) + [", ".join(alone.keys())]
        for k in range(3):
            yy = yi + (1 - k) * h
            ax.barh(yy, vals[k] - x0, left=x0, height=h - 0.05, color=SERIES[k], linewidth=0,
                    label=labels[k] if yi == y[0] else None)
            inside = vals[k] - x0 > 0.006 * len(names[k]) + 0.02  # does the name fit in the bar?
            if inside:
                ax.text(x0 + 0.006, yy, names[k], va="center", ha="left", fontsize=7.5, color="#ffffff")
            spec = names[k] if k < 2 else ", ".join(alone.keys())
            mark = "  \u2190 recommended" if spec == chosen else ""
            ax.text(vals[k] + 0.006, yy, f"{vals[k]:.1%}" + ("" if inside else f"  {names[k]}") + mark,
                    va="center", fontsize=8, color=TEXT if mark else TEXT2,
                    fontweight="bold" if mark else "normal")
        yy = yi - h
        ax.plot([pred, pred], [yy - h / 2, yy + h / 2], color=TEXT, linewidth=2,
                label="Predicted before rewriting" if yi == y[0] else None)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(x0, 1.12)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Bytes skipped, measured on the rewritten table (higher is better; axis starts at 40%)")
    ax.set_title("Two partition fields vs. one, on queries that filter both", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=4, fontsize=8.5,
              handlelength=1.4, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def chart_sizing(plt, sized, bar, path):
    """Each sized spec's share of bytes in files of at least the minimum size; specs under the
    bar are rejected. Kept specs in series blue, rejected in gray."""
    fig, ax = plt.subplots(figsize=(9, 0.34 * len(sized) + 1.5))
    y = np.arange(len(sized))[::-1]
    for yi, (spec, s, ok) in zip(y, sized):
        ax.barh(yi, s.healthy_bytes_share, height=0.62, color=SERIES[0] if ok else "#b5b5b5", linewidth=0)
        note = f"{s.healthy_bytes_share:.0%}  ·  {s.partitions:,.0f} partitions, median file " \
               f"{s.median_file_bytes / 1024:,.0f} KiB" + ("" if ok else "  ·  rejected")
        ax.text(s.healthy_bytes_share + 0.01, yi, note, va="center", fontsize=8, color=TEXT if ok else TEXT2)
    ax.axvline(bar, color=TEXT, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(bar, len(sized) - 0.35, f"  {bar:.0%} of bytes must sit in healthy files",
            fontsize=8, color=TEXT, va="bottom")
    ax.set_yticks(y, [spec for spec, _, _ in sized], fontsize=8.5)
    ax.set_xlim(0, 1.55)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of bytes in files of at least the minimum size (128 MiB at full scale)")
    ax.set_title("File-size check: which partition specs survive (store on one day)", pad=14)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
