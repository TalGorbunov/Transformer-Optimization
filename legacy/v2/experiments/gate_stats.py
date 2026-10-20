#!/usr/bin/env python3
"""Deployed-gate statistics per task from two-pass eval.csv files: true evidence, kept, false and missed frames per
question, exact-set rate, per-frame recall and specificity (negatives = N frames minus the evidence; N from --n).
A two-pass eval.csv stores n_evid = frames read, so true evidence = kept - gate_fp + gate_fn.

Anchor: the "Deployed at N=64, per question" table of docs/gate_design_2026-10-14/oracle_vs_gate_tables.md
(VNBench fold gates: 2.90 evidence/q, 3.52 kept, 0.64 false, 0.01 missed, exact set 0.908, recall 0.995, spec 0.990).

  python experiments/gate_stats.py --title "VNBench fold gates, planted N=64" --n 64 \
      --glob 'outputs/scaleup/vnbench/qwen2.5-vl-7b/s4_method/native_mp151200/planted_N64/twopass_fold*/2*/eval.csv'
"""
from __future__ import annotations

import argparse
import csv
import glob
from collections import defaultdict
from typing import Dict, List


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--title", required=True, help="heading of the printed table")
    parser.add_argument("--n", type=int, required=True, help="frames per question (N), for the specificity denominator")
    parser.add_argument("--glob", nargs="+", required=True, help="eval.csv globs; all matches are pooled")
    return parser


def read_rows(patterns: List[str]) -> List[dict]:
    rows: List[dict] = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            with open(path, newline="") as handle:
                rows += list(csv.DictReader(handle))
    return rows


def stats_line(task: str, rows: List[dict], n_frames: int) -> str:
    kept = sum(len(row["kept"].split()) for row in rows)
    false_frames = sum(float(row["gate_fp"]) for row in rows)
    missed_frames = sum(float(row["gate_fn"]) for row in rows)
    evidence = kept - false_frames + missed_frames
    exact = sum(1 for row in rows if row["gate_fp"] == "0" and row["gate_fn"] == "0") / len(rows)
    zero = sum(1 for row in rows if len(row["kept"].split()) == 0) / len(rows)
    negatives = n_frames * len(rows) - evidence
    count = len(rows)
    return (f"| {task} | {evidence / count:.2f} | {kept / count:.2f} | {false_frames / count:.2f} | "
            f"{missed_frames / count:.2f} | {exact:.3f} | {(evidence - missed_frames) / evidence:.3f} | "
            f"{1 - false_frames / negatives:.3f} | {zero:.2f} |")


def main() -> None:
    args = build_parser().parse_args()
    rows = read_rows(args.glob)
    by_task: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        by_task[row["qtype"]].append(row)
    by_task["ALL"] = rows
    print(f"\n### {args.title} ({len(rows)} rows)\n")
    print("| task | evidence/q | kept/q | false/q | missed/q | exact set | frame recall | frame spec | rows kept 0 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for task in sorted(by_task, key=lambda name: (name == "ALL", name)):
        print(stats_line(task, by_task[task], args.n))


if __name__ == "__main__":
    main()
