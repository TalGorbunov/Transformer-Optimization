#!/usr/bin/env python3
"""Sprint cell C1: the rank-and-extend read against the thresholded two-pass on the same rows.

Joins the extend run's eval.csv (columns extend_reads, extend_answers, read_fp, read_fn, n_read) with the
thresholded fold-A two-pass eval.csv at the same N by qid, and reports pooled and per-task accuracy of both,
the number of reads and frames per question, the final set's false and missed frames, and how the extend
answer sequence behaved (stopped at the cap, changed at the last extension).
Usage: python extend_compare.py --extend <run dir> --threshold <run dir> --out <md>
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


def load(path: Path) -> Dict[str, Dict[str, str]]:
    with (path / "eval.csv").open(newline="") as fh:
        return {r["qid"]: r for r in csv.DictReader(fh)}


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def fmt(v: float, digits: int = 3) -> str:
    return "" if v != v else f"{v:.{digits}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extend", type=Path, required=True)
    ap.add_argument("--threshold", type=Path, required=True)
    ap.add_argument("--cap", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    ext, thr = load(args.extend), load(args.threshold)
    shared = sorted(set(ext) & set(thr))
    if not shared:
        raise SystemExit(f"no shared qids between {args.extend} and {args.threshold}")
    by_task: Dict[str, List[str]] = defaultdict(list)
    for q in shared:
        by_task[ext[q]["qtype"]].append(q)
    lines = [f"# Rank-and-extend vs thresholded two-pass (sprint C1)", "",
             f"extend run `{args.extend}`, threshold run `{args.threshold}`, {len(shared)} shared rows.", "",
             "| task | rows | acc extend | acc threshold | reads/q | frames read/q (extend) | frames read/q (threshold) | "
             "false/q extend | missed/q extend | false/q threshold | exact set extend | exact set threshold | stopped at cap |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def summarise(qids: List[str]) -> Dict[str, float]:
        e = [ext[q] for q in qids]
        t = [thr[q] for q in qids]
        return {
            "rows": len(qids),
            "acc_e": mean([float(r["correct"]) for r in e]),
            "acc_t": mean([float(r["correct"]) for r in t]),
            "reads": mean([float(r["extend_reads"]) for r in e if r["extend_reads"]]),
            "frames_e": mean([float(r["n_read"]) for r in e if r["n_read"]]),
            "frames_t": mean([float(r.get("n_read") or r["n_evid"]) for r in t if (r.get("n_read") or r["n_evid"])]),
            "fp_e": mean([float(r["read_fp"]) for r in e if r["read_fp"]]),
            "fn_e": mean([float(r["read_fn"]) for r in e if r["read_fn"]]),
            "fp_t": mean([float(r["gate_fp"]) for r in t if r["gate_fp"]]),
            "exact_e": mean([1.0 if (r["read_fp"] == "0" and r["read_fn"] == "0") else 0.0 for r in e if r["read_fp"]]),
            "exact_t": mean([1.0 if (r["gate_fp"] == "0" and r["gate_fn"] == "0") else 0.0 for r in t if r["gate_fp"]]),
            "at_cap": mean([1.0 if int(r["n_read"] or 0) >= args.cap else 0.0 for r in e]),
        }

    def row(name: str, s: Dict[str, float]) -> str:
        return (f"| {name} | {s['rows']} | {fmt(s['acc_e'])} | {fmt(s['acc_t'])} | {fmt(s['reads'], 1)} | {fmt(s['frames_e'], 1)} | "
                f"{fmt(s['frames_t'], 1)} | {fmt(s['fp_e'], 2)} | {fmt(s['fn_e'], 2)} | {fmt(s['fp_t'], 2)} | {fmt(s['exact_e'])} | "
                f"{fmt(s['exact_t'])} | {fmt(s['at_cap'])} |")

    for task in sorted(by_task):
        lines.append(row(task, summarise(by_task[task])))
    lines.append(row("pooled", summarise(shared)))
    changed_last = [q for q in shared if ext[q]["extend_answers"] and len(set(ext[q]["extend_answers"].split()[-2:])) > 1]
    lines += ["", f"Rows whose answer changed at the final extension (stopped by the cap, not by stability): {len(changed_last)}.",
              "", "Answer sequences of the first 12 wrong extend rows that the threshold got right:", ""]
    shown = 0
    for q in shared:
        if ext[q]["correct"] == "0" and thr[q]["correct"] == "1" and shown < 12:
            lines.append(f"- {q} ({ext[q]['qtype']}): gold {ext[q]['gold']}, extend {ext[q]['extend_answers']}, threshold {thr[q]['pred']}")
            shown += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
