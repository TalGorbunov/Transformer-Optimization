#!/usr/bin/env python3
"""Per-task accuracy table over several eval.csv run sets (newest run dir per cell; folds pooled).

Each --set is a name followed by one or more eval.csv globs; for every <cell>/<timestamp>/eval.csv match the newest
timestamp per cell is kept, so a glob over 'twopass_fold*/2*/eval.csv' pools the two folds' latest runs. --common
restricts every set to the qids present in all sets; --filter col=value keeps only matching rows.

Anchor: the per-task tables of docs/gate_design_2026-10-14/oracle_vs_gate_tables.md (VNBench planted N=64:
plain 0.717, two-pass oracle 0.877, fold gates 0.866, union gate 0.876 on the ALL row).

  python experiments/pertask_table.py --title "VNBench planted N=64" --common \
      --set plain 'outputs/scaleup/vnbench/qwen2.5-vl-7b/s1_eval/native_mp151200/planted_N64/plain/2*/eval.csv' \
      --set oracle 'outputs/scaleup/vnbench/qwen2.5-vl-7b/s4_method/native_mp151200/planted_N64/twopass_oracle/2*/eval.csv'
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from typing import Dict, List


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--title", required=True, help="heading of the printed table")
    parser.add_argument("--set", action="append", nargs="+", metavar=("NAME", "GLOB"), required=True,
                        help="a column: its name, then eval.csv globs")
    parser.add_argument("--key", default="qtype", help="eval.csv column that names the task")
    parser.add_argument("--common", action="store_true", help="restrict every set to the qids shared by all sets")
    parser.add_argument("--filter", default=None, help="col=value row filter applied to every set")
    return parser


def newest_per_parent(patterns: List[str]) -> List[str]:
    """<cell>/<timestamp>/eval.csv matches collapse to the newest timestamp per <cell>."""
    chosen: Dict[str, str] = {}
    for pattern in patterns:
        for path in glob.glob(pattern):
            parent = os.path.dirname(os.path.dirname(path))
            if parent not in chosen or path > chosen[parent]:
                chosen[parent] = path
    return sorted(chosen.values())


def load_rows(paths: List[str]) -> List[dict]:
    rows: List[dict] = []
    for path in paths:
        with open(path, newline="") as handle:
            rows += list(csv.DictReader(handle))
    return rows


def load_sets(args: argparse.Namespace) -> Dict[str, List[dict]]:
    sets: Dict[str, List[dict]] = {}
    for name, *patterns in args.set:
        paths = newest_per_parent(patterns)
        if not paths:
            print(f"[{name}] NO FILES for {patterns}", file=sys.stderr)
            continue
        rows = load_rows(paths)
        if args.filter:
            column, value = args.filter.split("=", 1)
            rows = [row for row in rows if row[column] == value]
        sets[name] = rows
        print(f"[{name}] {len(rows)} rows from {len(paths)} files", file=sys.stderr)
        for path in paths:
            print("    " + path, file=sys.stderr)
    if args.common:
        shared = None
        for rows in sets.values():
            qids = {row["qid"] for row in rows}
            shared = qids if shared is None else shared & qids
        sets = {name: [row for row in rows if row["qid"] in shared] for name, rows in sets.items()}
        print(f"common qids: {len(shared)}", file=sys.stderr)
    return sets


def cell(rows: List[dict]) -> str:
    if not rows:
        return "—"
    return f"{sum(int(row['correct']) for row in rows) / len(rows):.3f} ({len(rows)})"


def main() -> None:
    args = build_parser().parse_args()
    sets = load_sets(args)
    tasks = sorted({row[args.key] for rows in sets.values() for row in rows})
    names = list(sets)
    print(f"\n### {args.title}\n")
    print("| task | " + " | ".join(f"{name} (n)" for name in names) + " |")
    print("|---|" + "---|" * len(names))
    for task in tasks:
        print(f"| {task} | " + " | ".join(cell([row for row in sets[name] if row[args.key] == task]) for name in names) + " |")
    print("| **ALL** | " + " | ".join(cell(sets[name]) for name in names) + " |")


if __name__ == "__main__":
    main()
