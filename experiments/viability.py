"""Viability experiment: does select -> verify -> commit work for Iceberg layouts?

For each TPC-H table (lineitem, orders) at a given scale factor:

1. write the table unclustered (dbgen order) to a local Iceberg catalog;
2. run the advisor with a TPC-H workload (22 queries x N literal-shifted variants);
3. physically write every verified candidate plus the paper's expert key, and measure
   real pruning with pyiceberg's planner;
4. report verifier accuracy (R^2 of predicted vs. observed per-scan bytes read, paper
   Figure 9), heuristic-vs-verified ranking, and recommended vs. expert pruning.

Usage::

    python experiments/viability.py --sf 1 --variants 5 --sample-fraction 0.1
"""

from __future__ import annotations

import argparse
import os
import shutil
import time

import numpy as np

from auto_iceberg_partitioner import Advisor, AdvisorConfig, Layout, SortSpec, Workload, bench

EXPERT = {"lineitem": "l_shipdate", "orders": "o_orderdate"}


def spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    if len(a) < 2:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def run_table(con, catalog, name: str, sql: list[str], args, out: list[str]) -> None:
    data = bench.fetch_arrow(con, f"SELECT * FROM {name}")
    target = max(1, data.nbytes // args.files)
    t0 = time.time()
    base = bench.write_table(catalog, f"bench.{name}", data, None, target, con)
    write_s = time.time() - t0

    total_bytes = sum(t.file.file_size_in_bytes for t in base.scan().plan_files())
    cfg = AdvisorConfig(sample_bytes=total_bytes * args.sample_fraction, top_k_verify=args.top_k)
    t0 = time.time()
    adv = Advisor(base, [(q, args.weight) for q in sql], table_name=name, dialect="duckdb",
                  config=cfg, now_ms=0)
    rec = adv.recommend()
    advise_s = time.time() - t0

    wl = adv.workload
    expert = Layout(sort=SortSpec((EXPERT[name],)))
    layouts = {c.layout.key: c for c in rec.candidates if c.verified is not None}
    rows = []
    preds, obs = [], []
    for key, c in layouts.items():
        phys = bench.write_table(catalog, f"bench.{name}_cand", data, c.layout, target, con)
        truth = bench.measure_pruning(phys, wl)
        preds.append(c.replay.bytes_fraction)
        obs.append(truth.bytes_fraction)
        rows.append((c, 1 - c.replay.bytes_fraction.mean(), 1 - truth.bytes_fraction.mean(),
                     bench.r_squared(truth.bytes_fraction, c.replay.bytes_fraction)))
    if expert.key not in layouts:
        phys = bench.write_table(catalog, f"bench.{name}_cand", data, expert, target, con)
        expert_actual = 1 - bench.measure_pruning(phys, wl).bytes_fraction.mean()
    else:
        expert_actual = next(r[2] for r in rows if r[0].layout.key == expert.key)
    base_actual = 1 - bench.measure_pruning(base, wl).bytes_fraction.mean()
    r2 = bench.r_squared(np.concatenate(obs), np.concatenate(preds)) if obs else float("nan")
    rec_actual = next((r[2] for r in rows if rec.best and r[0].layout.key == rec.best.layout.key), base_actual)

    heur = [r[0].heuristic for r in rows]
    actual = [r[2] for r in rows]
    out += [
        f"## {name}",
        "",
        f"- rows {int(data.num_rows):,}; files {len(list(base.scan().plan_files()))}; "
        f"write {write_s:.1f}s; advise {advise_s:.1f}s "
        f"(sample {rec.stats.get('sample_fraction', 0):.0%} of rows, {rec.stats.get('sample_files')} files)",
        f"- scans {len(wl)} (weight {args.weight} each); action **{rec.action}** -> `{rec.layout}`",
        f"- bytes skipped, measured on physically written tables: unclustered {base_actual:.1%}, "
        f"expert `{expert}` {expert_actual:.1%}, **recommended {rec_actual:.1%}**",
        f"- verifier accuracy R^2 over {sum(len(o) for o in obs)} (scan, layout) points: **{r2:.4f}** "
        "(paper: 0.998)",
        f"- rank correlation heuristic vs. actual among verified candidates: {spearman(heur, actual):.2f} "
        "(why verification matters)",
        "",
        "| layout | heuristic | verified | predicted skipped | actual skipped | R^2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c, p, a, r in sorted(rows, key=lambda r: -r[2]):
        mark = " **(chosen)**" if rec.best and c.layout.key == rec.best.layout.key else ""
        out.append(f"| `{c.layout}`{mark} | {c.heuristic:.1f} | {c.verified:.1f} | {p:.1%} | {a:.1%} | {r:.3f} |")
    out.append("")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sf", type=float, default=1.0)
    ap.add_argument("--variants", type=int, default=5)
    ap.add_argument("--sample-fraction", type=float, default=0.1)
    ap.add_argument("--files", type=int, default=400, help="approximate data files per table")
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--weight", type=float, default=30.0, help="runs per query in the window")
    ap.add_argument("--warehouse", default=os.path.join(os.path.dirname(__file__), "warehouse"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    shutil.rmtree(args.warehouse, ignore_errors=True)
    con = bench.tpch_connection(args.sf)
    catalog = bench.sql_catalog(args.warehouse)
    sql = bench.tpch_workload(con, variants=args.variants)
    out = [
        f"# Viability: TPC-H SF{args.sf:g}",
        "",
        f"{len(sql)} queries ({args.variants} variants of each TPC-H query); "
        f"sample fraction {args.sample_fraction:.0%}; ~{args.files} files per table; top-K {args.top_k}.",
        "",
    ]
    for name in ("lineitem", "orders"):
        run_table(con, catalog, name, sql, args, out)
    text = "\n".join(out)
    print(text)
    path = args.out or os.path.join(os.path.dirname(__file__), "results", f"viability_sf{args.sf:g}.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text + "\n")
    shutil.rmtree(args.warehouse, ignore_errors=True)


if __name__ == "__main__":
    main()
