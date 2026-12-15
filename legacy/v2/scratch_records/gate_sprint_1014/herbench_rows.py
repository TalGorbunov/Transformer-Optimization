#!/usr/bin/env python3
"""Sprint F3 HERBench row: plain vs union-gate two-pass vs oracle two-pass on the same pinned rows (2026-10-15).

Joins the eval.csv of up to three runs by qid and reports per-task and pooled accuracy, plus the union gate's kept
frames, false and missed frames per question and the share of questions whose kept set covers every evidence frame.
A run that has not finished yet is left out (its column stays empty) so the table can be regenerated later.
Usage: python herbench_rows.py --oracle DIR --union DIR [--plain DIR] --out TABLE.md
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional


def load(path: Optional[Path]) -> Dict[str, Dict[str, str]]:
    if path is None or not (path / "eval.csv").exists():
        return {}
    with (path / "eval.csv").open(newline="") as fh:
        return {r["qid"]: r for r in csv.DictReader(fh)}


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def fmt(v: float, digits: int = 3) -> str:
    return "" if v != v else f"{v:.{digits}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oracle", type=Path, required=True)
    ap.add_argument("--union", type=Path, required=True)
    ap.add_argument("--plain", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    runs = {"plain": load(args.plain), "union": load(args.union), "oracle": load(args.oracle)}
    present = [name for name, rows in runs.items() if rows]
    shared = sorted(set.intersection(*(set(runs[n]) for n in present)))
    if not shared:
        raise SystemExit("no shared qids across the present runs")
    by_task: Dict[str, List[str]] = defaultdict(list)
    for q in shared:
        by_task[runs[present[0]][q]["qtype"]].append(q)
    lines = ["# HERBench planted N=64, 1 MP: plain vs union-gate two-pass vs oracle two-pass (sprint F3)", "",
             f"runs: " + "; ".join(f"{n} `{getattr(args, n)}`" for n in present) + f"; {len(shared)} shared rows.", "",
             "| task | rows | plain | union gate | oracle | kept/q (union) | false/q | missed/q | covers all evidence | n_evid/q |",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def summarise(qids: List[str]) -> str:
        acc = {n: mean([float(runs[n][q]["correct"]) for q in qids]) if runs[n] else float("nan") for n in runs}
        u = [runs["union"][q] for q in qids] if runs["union"] else []
        kept = mean([float(r["n_read"]) for r in u if r["n_read"]])
        fp = mean([float(r["gate_fp"]) for r in u if r["gate_fp"]])
        fn = mean([float(r["gate_fn"]) for r in u if r["gate_fn"]])
        cover = mean([1.0 if r["gate_fn"] == "0" else 0.0 for r in u if r["gate_fn"]])
        # in a model-gated run n_evid is the kept count; the true evidence count is kept - false + missed
        n_evid = mean([float(r["n_read"]) - float(r["gate_fp"]) + float(r["gate_fn"]) for r in u if r["gate_fp"]])
        return (f"{len(qids)} | {fmt(acc['plain'])} | {fmt(acc['union'])} | {fmt(acc['oracle'])} | {fmt(kept, 2)} | "
                f"{fmt(fp, 2)} | {fmt(fn, 2)} | {fmt(cover)} | {fmt(n_evid, 2)} |")

    for task in sorted(by_task):
        lines.append(f"| {task} | {summarise(by_task[task])}")
    lines.append(f"| **pooled** | {summarise(shared)}")
    if runs["union"]:
        covered = [q for q in shared if runs["union"][q]["gate_fn"] == "0"]
        missed = [q for q in shared if runs["union"][q]["gate_fn"] not in ("", "0")]
        lines += ["", "Union-gate rows split by whether the kept set covers every evidence frame "
                  "(accuracy of union / oracle / plain on the same rows):"]
        for name, qids in (("covers all evidence", covered), ("misses >= 1 evidence frame", missed)):
            accs = {n: fmt(mean([float(runs[n][q]["correct"]) for q in qids])) if runs[n] else "" for n in runs}
            fp = mean([float(runs["union"][q]["gate_fp"]) for q in qids])
            lines.append(f"- {name}: {len(qids)} rows, union {accs['union']}, oracle {accs['oracle']}, "
                         f"plain {accs['plain']}, false frames/q {fmt(fp, 2)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
