"""Outcomes report: re-run every scenario against physically written Iceberg tables, then render
the README charts.

Scenarios

* TPC-H ``lineitem`` and ``orders`` (dbgen order, i.e. unclustered by date), 22 queries x N
  literal-shifted variants. Expert key: the paper's Table 2 (ship / order date).
* Synthetic retail ``sales`` (types: uuid, timestamptz, time, decimal, float, ...), ingested
  three ways (backfill, nightly batch, streaming micro-batches) with a mixed workload; plus a
  star-join-only workload with and without dimension data (dynamic join filters).

For each scenario the current layout, the expert layout and the recommended layout are written
physically and measured with pyiceberg's planner. Every verified candidate is also written,
giving (predicted, observed) pairs for the verifier-accuracy plot.

Usage::

    uv run experiments/report.py --sf 1          # writes docs/img/*.png and results/report.{json,md}
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from auto_iceberg_partitioner import (
    Advisor,
    AdvisorConfig,
    Layout,
    SortSpec,
    TableProfile,
    Workload,
    bench,
)
from auto_iceberg_partitioner import warehouse as W
from auto_iceberg_partitioner.replay import replay
from auto_iceberg_partitioner.simulate import Sample, simulate_layout

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


@dataclass
class Scenario:
    name: str
    table: str
    expert: str
    action: str = ""
    layout: str = ""
    current: float = 0.0  # bytes skipped (weighted), measured
    expert_skipped: float = 0.0
    recommended: float = 0.0
    predicted: float = 0.0  # verifier's prediction for the recommended layout
    files_before: int = 0
    files_after: int = 0
    advise_seconds: float = 0.0
    notes: list[str] = field(default_factory=list)
    candidates: list[dict] = field(default_factory=list)  # heuristic, verified, predicted, actual


def weighted_skipped(truth, wl) -> float:
    w = np.array([s.weight for s in wl.scans])
    return float((w * (1 - truth.bytes_fraction)).sum() / w.sum())


class Runner:
    def __init__(self, args):
        self.args = args
        self.dir = os.path.join(HERE, "warehouse")
        shutil.rmtree(self.dir, ignore_errors=True)
        self.catalog = bench.sql_catalog(self.dir)
        self.n = 0
        self.points: list[dict] = []  # verifier accuracy (scan, layout) points

    def write(self, data, layout, **kw):
        self.n += 1
        return bench.write_table(self.catalog, f"bench.t{self.n}", data, layout, **kw)

    def run(self, sc: Scenario, table, sql, data, write_kw, *, dims=None, source="", config=None,
            measure_dims=None):
        t0 = time.time()
        adv = Advisor(table, sql, table_name=sc.table, dialect="duckdb", now_ms=0, dimensions=dims,
                      config=config or AdvisorConfig())
        rec = adv.recommend()
        sc.advise_seconds = time.time() - t0
        # Outcomes are measured with the filters the engine really prunes with (dynamic join
        # filters included), even when the advisor itself was not given the dimension data.
        wl = adv.workload if measure_dims is None else Workload.from_sql(
            sql, sc.table, table.schema(), dialect="duckdb", dimensions=measure_dims)
        sc.action, sc.layout, sc.notes = rec.action, str(rec.layout), list(rec.notes)
        sc.current = weighted_skipped(bench.measure_pruning(table, wl), wl)
        sc.files_before = TableProfile.from_table(table).num_files
        measured = {}
        for c in rec.candidates:
            if c.verified is None:
                continue
            phys = self.write(data, c.layout, **write_kw)
            truth = bench.measure_pruning(phys, wl)
            measured[c.layout.key] = (weighted_skipped(truth, wl), phys)
            sc.candidates.append({
                "layout": str(c.layout), "heuristic": c.heuristic, "verified": c.verified,
                "predicted": c.replay.bytes_skipped, "actual": measured[c.layout.key][0],
            })
            for p, o in zip(c.replay.bytes_fraction, truth.bytes_fraction):
                self.points.append({"source": source, "predicted": float(p), "observed": float(o)})
        expert = Layout(sort=SortSpec((sc.expert,)))
        if expert.key not in measured:
            phys = self.write(data, expert, **write_kw)
            measured[expert.key] = (weighted_skipped(bench.measure_pruning(phys, wl), wl), phys)
        sc.expert_skipped = measured[expert.key][0]
        if rec.action == "change" and rec.layout.key in measured:
            sc.recommended, phys = measured[rec.layout.key]
            sc.predicted = rec.best.replay.bytes_skipped
            sc.files_after = TableProfile.from_table(phys).num_files
        else:
            sc.recommended, sc.predicted, sc.files_after = sc.current, sc.current, sc.files_before
        print(f"{sc.name:28s} {sc.action:8s} {sc.layout:60s} current {sc.current:6.1%} "
              f"expert {sc.expert_skipped:6.1%} recommended {sc.recommended:6.1%} "
              f"(predicted {sc.predicted:6.1%}) {sc.advise_seconds:.1f}s", flush=True)
        return rec, adv


def tpch(r: Runner, out: list[Scenario]):
    a = r.args
    con = bench.tpch_connection(a.sf)
    sql = [(q, 30) for q in bench.tpch_workload(con, variants=a.variants)]
    sweep = None
    for name, expert in (("lineitem", "l_shipdate"), ("orders", "o_orderdate")):
        data = bench.fetch_arrow(con, f"SELECT * FROM {name}")
        kw = {"target_file_size_bytes": max(1, data.nbytes // a.files), "con": con}
        table = r.write(data, None, **kw)
        prof = TableProfile.from_table(table)
        # Guardrails scaled to the test table: its file size plays the role of 512 MiB.
        cfg = AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()),
                                      sample_bytes=prof.total_bytes * a.sample_fraction)
        sc = Scenario(f"TPC-H {name}", name, expert)
        rec, adv = r.run(sc, table, sql, data, kw, source="TPC-H", config=cfg)
        out.append(sc)
        if name == "lineitem":
            sweep = [dict(x, sf=a.sf) for x in sample_sweep(r, table, adv, rec, data, kw)]
    # The same sweep on a 10x smaller table: accuracy depends on sampled rows per shadow file.
    small = a.sf / 10
    con = bench.tpch_connection(small)
    sql = [(q, 30) for q in bench.tpch_workload(con, variants=a.variants)]
    data = bench.fetch_arrow(con, "SELECT * FROM lineitem")
    kw = {"target_file_size_bytes": max(1, data.nbytes // a.files), "con": con}
    table = r.write(data, None, **kw)
    adv = Advisor(table, sql, table_name="lineitem", dialect="duckdb", now_ms=0)
    rec = adv.recommend()
    print(f"  sweep at SF{small:g}", flush=True)
    sweep += [dict(x, sf=small) for x in sample_sweep(r, table, adv, rec, data, kw)]
    return sweep


def sample_sweep(r: Runner, table, adv, rec, data, kw) -> list[dict]:
    """Verifier R^2 vs. sample fraction, over the verified candidate layouts of lineitem."""
    prof = TableProfile.from_table(table)
    wl = adv.workload
    wl.scans = [s for s in wl.scans if s.predicates]
    layouts = [c.layout for c in rec.candidates if c.verified is not None]
    observed = [bench.measure_pruning(r.write(data, L, **kw), wl).bytes_fraction for L in layouts]
    cols = sorted({c for L in layouts for c in L.columns} | set(wl.column_frequency()))
    colproj = np.array([prof.colproj(s) for s in wl.scans])
    out = []
    for frac in (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
        r2s = []
        for seed in range(3 if frac < 1 else 1):
            sample = Sample.from_table(prof, cols, prof.total_bytes * frac, 10**9, seed=seed)
            pred = [replay(wl, simulate_layout(sample, L, prof.types, prof.rows_per_file(),
                                               prof.bytes_per_row)[0], colproj).bytes_fraction
                    for L in layouts]
            r2s.append(bench.r_squared(np.concatenate(observed), np.concatenate(pred)))
        out.append({"fraction": frac, "r2": float(np.mean(r2s)), "r2_min": float(np.min(r2s))})
        print(f"  sample {frac:5.0%}: R^2 {np.mean(r2s):.4f} (min {np.min(r2s):.4f})", flush=True)
    return out


def scaled(table) -> AdvisorConfig:
    """File-size guardrails scaled to a test table: its full file plays the role of 512 MiB."""
    prof = TableProfile.from_table(table)
    return AdvisorConfig.scaled_to(prof.full_file_bytes(prof.rows_per_file()))


def retail(r: Runner, out: list[Scenario]):
    a = r.args
    wh = W.generate(rows=a.retail_rows, days=60, seed=0)
    dims = W.dimension_objects(wh)
    sql = W.workload(wh, variants=3, seed=0)
    rpf = a.retail_rows_per_file
    backfill = wh.batches("backfill")[0]
    kw = {"rows_per_file": rpf}
    for mode in W.INGESTION_MODES:
        stream = mode == "streaming"
        table = r.write(wh.batches(mode), None, rows_per_file=rpf // 10 if stream else rpf)
        if stream:  # the table's target size is the compacted size; the sink never reaches it
            bpr = TableProfile.from_table(table).bytes_per_row
            with table.transaction() as tx:
                tx.set_properties({"write.target-file-size-bytes": str(int(rpf * bpr))})
            table = r.catalog.load_table(f"bench.t{r.n}")
        sc = Scenario(f"Retail sales ({mode})", "sales", "event_ts")
        r.run(sc, table, sql, backfill, kw, dims=dims, source="Retail warehouse", config=scaled(table))
        out.append(sc)
    joins = [(q, w) for n, q, w in W.templated(wh, variants=3, seed=0)
             if n in ("date_join", "item_join", "vip_semijoin")]
    table = r.write(backfill, None, **kw)
    for label, d in (("star joins, no dimension data", None), ("star joins, with dimensions", dims)):
        sc = Scenario(f"Retail sales ({label})", "sales", "sold_date_sk")
        r.run(sc, table, joins, backfill, kw, dims=d, source="Retail warehouse", measure_dims=dims,
              config=scaled(table))
        out.append(sc)


# --------------------------------------------------------------------------- charts

# Reference categorical palette (light mode), slots in fixed order; text and grid inks.
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"


def _style(plt):
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": TEXT, "legend.frameon": False, "axes.axisbelow": True,
    })


def chart_outcomes(plt, scenarios: list[Scenario], path: str):
    names = [s.name for s in scenarios]
    vals = [[s.current for s in scenarios], [s.expert_skipped for s in scenarios],
            [s.recommended for s in scenarios]]
    labels = ["Current layout", "Expert key (single-column sort)", "Recommended"]
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(names) + 1.4))
    h = 0.26
    y = np.arange(len(names))[::-1]
    for i, (v, lab) in enumerate(zip(vals, labels)):
        ax.barh(y + (1 - i) * h, v, height=h - 0.04, color=SERIES[i], label=lab, linewidth=0)
    for yi, v in zip(y, vals[2]):  # direct-label the recommended bar only
        ax.text(v + 0.01, yi - h, f"{v:.0%}", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Bytes skipped by file pruning, weighted by query frequency (higher is better)")
    ax.set_title("Measured pruning on physically rewritten Iceberg tables", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.1), ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def chart_accuracy(plt, points: list[dict], path: str):
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    for i, src in enumerate(sorted({p["source"] for p in points})):
        pts = [p for p in points if p["source"] == src]
        x = np.array([p["predicted"] for p in pts])
        y = np.array([p["observed"] for p in pts])
        r2 = bench.r_squared(y, x)
        ax.scatter(x, y, s=12, color=SERIES[i], alpha=0.55, edgecolors=SURFACE, linewidths=0.4,
                   label=f"{src}  (R² = {r2:.4f}, n = {len(pts):,})")
    ax.plot([0, 1], [0, 1], color=TEXT2, linewidth=1, linestyle="--", zorder=0)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Predicted fraction of bytes read (shadow simulation)")
    ax.set_ylabel("Observed fraction of bytes read (pyiceberg planner)")
    ax.set_title("Verifier accuracy, one point per (query, layout)")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def chart_sample(plt, sweep: list[dict], path: str):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    sfs = sorted({s["sf"] for s in sweep}, reverse=True)
    for i, sf in enumerate(sfs):
        pts = [s for s in sweep if s["sf"] == sf]
        x = [s["fraction"] for s in pts]
        y = [s["r2"] for s in pts]
        ax.plot(x, y, color=SERIES[i], linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"TPC-H SF{sf:g} lineitem")
        ax.annotate(f"SF{sf:g}", (x[0], y[0]), textcoords="offset points", xytext=(-8, 0),
                    ha="right", va="center", fontsize=9, color=TEXT)
    fr = sorted({s["fraction"] for s in sweep})
    ax.set_xscale("log")
    ax.set_xticks(fr, [f"{f:.0%}" for f in fr])
    ax.minorticks_off()
    lo = min(s["r2"] for s in sweep)
    ax.set_ylim(min(0.9, lo - 0.01), 1.005)
    ax.set_xlim(fr[0] / 1.6, fr[-1] * 1.2)
    ax.set_xlabel("Fraction of the table sampled for shadow verification")
    ax.set_ylabel("R², predicted vs. observed")
    ax.set_title("Verifier accuracy vs. sample size", pad=10)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def chart_heuristic(plt, scenarios: list[Scenario], path: str):
    picks = [s for s in scenarios if s.name in ("TPC-H lineitem", "Retail sales (backfill)")]
    fig, axes = plt.subplots(1, len(picks), figsize=(4.4 * len(picks), 3.8), squeeze=False)
    for ax, s, color in zip(axes[0], picks, SERIES):
        h = np.array([c["heuristic"] for c in s.candidates])
        a = np.array([c["actual"] for c in s.candidates])
        ax.scatter(h, a, s=40, color=color, edgecolors=SURFACE, linewidths=1.5, zorder=3,
                   label="verified candidate")
        best, top = int(np.argmax(a)), int(np.argmax(h))
        ax.scatter([h[best]], [a[best]], s=170, facecolors="none", edgecolors=TEXT, linewidths=1.2,
                   zorder=4, label="best measured")
        ax.scatter([h[top]], [a[top]], s=170, marker="s", facecolors="none", edgecolors=TEXT2,
                   linewidths=1.2, linestyle=(0, (2, 2)), zorder=4, label="heuristic's top pick")
        ax.set_title(s.name, fontsize=10.5)
        ax.set_xlabel("Heuristic benefit estimate (scans saved)")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1%}"))
    axes[0][0].set_ylabel("Measured bytes skipped")
    fig.suptitle("Heuristic estimates vs. measured outcome, verified candidates", x=0.02, ha="left",
                 fontweight="bold", fontsize=12)
    handles, labels = axes[0][-1].get_legend_handles_labels()
    fig.legend(handles[1:], labels[1:], loc="lower center", ncol=2, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_markdown(scenarios, sweep, points, path):
    lines = ["# Outcomes report", "", "Generated by `experiments/report.py`. Bytes skipped are measured "
             "with pyiceberg's planner on physically written tables and weighted by query frequency.", "",
             "| scenario | action | recommended layout | current | expert | recommended | predicted | files before -> after |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for s in scenarios:
        lines.append(f"| {s.name} | {s.action} | `{s.layout}` | {s.current:.1%} | {s.expert_skipped:.1%} | "
                     f"**{s.recommended:.1%}** | {s.predicted:.1%} | {s.files_before} -> {s.files_after} |")
    lines += ["", "## Notes", ""]
    for s in scenarios:
        for n in s.notes:
            lines.append(f"- {s.name}: {n}")
    if sweep:
        lines += ["", "## Sample fraction vs. verifier R² (lineitem)", "",
                  "| scale | fraction | mean R² | min R² |", "|---|---:|---:|---:|"]
        lines += [f"| SF{s['sf']:g} | {s['fraction']:.0%} | {s['r2']:.4f} | {s['r2_min']:.4f} |" for s in sweep]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sf", type=float, default=1.0)
    ap.add_argument("--variants", type=int, default=5)
    ap.add_argument("--files", type=int, default=400, help="approximate files per TPC-H table")
    ap.add_argument("--sample-fraction", type=float, default=0.1)
    ap.add_argument("--retail-rows", type=int, default=1_000_000)
    ap.add_argument("--retail-rows-per-file", type=int, default=5_000)
    ap.add_argument("--img", default=os.path.join(ROOT, "docs", "img"))
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--charts-only", action="store_true", help="re-render from results/report.json")
    args = ap.parse_args()
    os.makedirs(args.img, exist_ok=True)
    os.makedirs(args.results, exist_ok=True)
    js = os.path.join(args.results, "report.json")

    if args.charts_only:
        raw = json.load(open(js))
        scenarios = [Scenario(**s) for s in raw["scenarios"]]
        sweep, points = raw["sweep"], raw["points"]
    else:
        r = Runner(args)
        scenarios: list[Scenario] = []
        sweep = tpch(r, scenarios)
        retail(r, scenarios)
        points = r.points
        with open(js, "w") as f:
            json.dump({"args": vars(args), "scenarios": [asdict(s) for s in scenarios],
                       "sweep": sweep, "points": points}, f, indent=1)
        shutil.rmtree(r.dir, ignore_errors=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    chart_outcomes(plt, scenarios, os.path.join(args.img, "outcomes.png"))
    chart_accuracy(plt, points, os.path.join(args.img, "verifier_accuracy.png"))
    if sweep:
        chart_sample(plt, sweep, os.path.join(args.img, "sample_fraction.png"))
    chart_heuristic(plt, scenarios, os.path.join(args.img, "heuristic_vs_measured.png"))
    write_markdown(scenarios, sweep, points, os.path.join(args.results, "report.md"))
    print("charts ->", args.img)


if __name__ == "__main__":
    main()
