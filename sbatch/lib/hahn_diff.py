#!/usr/bin/env python3
"""Compare two probe_hahn.py run dirs made by sbatch/parity_hahn.sbatch (side A = legacy/v3, side B = the tree
under test; same flags, same GPU, same job): restructure step R11's GPU proof.

The pairs of a seed are the same on both sides (the pair builders moved unchanged, one rng) and one GPU is
deterministic, so pairs.csv, logits.csv and controls.csv are expected to be equal byte for byte: that is the
first check and the verdict IDENTICAL. When a file differs, the plan's stop rule is applied instead: per
(qtype, arm, layer, locus) the two sides' median ||delta h|| may differ by no more than that cell's replay floor
(the largest ||delta h|| the same input gave when it was forwarded twice, controls.csv kind = replay, either
side); pairs.csv must then still hold the same (qid, flip_t) pairs.

Prints one markdown block and exits 1 on DIFFERS (different pairs, or a median outside the replay floor).
Usage:
  python sbatch/lib/hahn_diff.py --a <output root A> --b <output root B>
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Dict, List, Sequence, Tuple

FILES = ("pairs.csv", "logits.csv", "controls.csv")
Cell = Tuple[str, str, str, str]                     # (qtype, arm, layer, locus)


def single_run_dir(root: Path) -> Path:
    runs = sorted(child for child in root.iterdir() if (child / "pairs.csv").is_file())
    if len(runs) != 1:
        raise SystemExit(f"{root}: expected one run dir with pairs.csv, found {[run.name for run in runs]}")
    return runs[0]


def read_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def medians(rows: Sequence[Dict[str, str]]) -> Dict[Cell, float]:
    values: Dict[Cell, List[float]] = defaultdict(list)
    for row in rows:
        values[(row["qtype"], row["arm"], row["layer"], row["locus"])].append(float(row["dnorm"]))
    return {cell: median(cell_values) for cell, cell_values in values.items()}


def replay_floors(*control_tables: Sequence[Dict[str, str]]) -> Dict[Cell, float]:
    """Per cell, the largest replay ||delta h|| of either side."""
    floors: Dict[Cell, float] = defaultdict(float)
    for rows in control_tables:
        for row in rows:
            if row["kind"] == "replay":
                cell = (row["qtype"], row["arm"], row["layer"], row["locus"])
                floors[cell] = max(floors[cell], float(row["dnorm"]))
    return floors


def compare_medians(a_dir: Path, b_dir: Path) -> Tuple[bool, List[str]]:
    """(inside the floor, report lines) for two runs whose files are not byte-equal."""
    a_pairs, b_pairs = read_rows(a_dir / "pairs.csv"), read_rows(b_dir / "pairs.csv")
    a_keys = {(row["qid"], row["flip_t"]) for row in a_pairs}
    b_keys = {(row["qid"], row["flip_t"]) for row in b_pairs}
    if a_keys != b_keys:
        return False, [f"- the sides hold different pairs: {len(a_keys - b_keys)} only in A, "
                       f"{len(b_keys - a_keys)} only in B"]
    floors = replay_floors(read_rows(a_dir / "controls.csv"), read_rows(b_dir / "controls.csv"))
    a_medians, b_medians = medians(a_pairs), medians(b_pairs)
    lines = ["", "| qtype | arm | layer | locus | median A | median B | gap | replay floor | inside |",
             "|---|---|---|---|---|---|---|---|---|"]
    inside_all = True
    for cell in sorted(a_medians):
        gap = abs(a_medians[cell] - b_medians[cell])
        inside = gap <= floors.get(cell, 0.0)
        inside_all = inside_all and inside
        lines.append("| " + " | ".join(cell) + f" | {a_medians[cell]:.4g} | {b_medians[cell]:.4g} | {gap:.3g} | "
                     f"{floors.get(cell, 0.0):.3g} | {'yes' if inside else 'NO'} |")
    return inside_all, lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=Path, required=True, help="side A: --output of the legacy/v3 run")
    parser.add_argument("--b", type=Path, required=True, help="side B: --output of the run of the tree under test")
    parser.add_argument("--cell", default="flip probe", help="name printed in the report")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    a_dir, b_dir = single_run_dir(args.a), single_run_dir(args.b)
    lines = [f"### {args.cell}: A `{a_dir}` vs B `{b_dir}`"]
    differing = []
    for name in FILES:
        same = (a_dir / name).read_bytes() == (b_dir / name).read_bytes()
        rows = len((a_dir / name).read_bytes().splitlines()) - 1
        lines.append(f"- `{name}`: {rows} rows in A: {'IDENTICAL' if same else 'differs'}")
        if not same:
            differing.append(name)
    if not differing:
        lines.append("- verdict: IDENTICAL")
        print("\n".join(lines))
        return 0
    inside, median_lines = compare_medians(a_dir, b_dir)
    lines += median_lines
    lines.append(f"- verdict: {'MEDIANS INSIDE THE REPLAY FLOOR' if inside else 'DIFFERS'} "
                 f"(not byte-equal: {', '.join(differing)})")
    print("\n".join(lines))
    return 0 if inside else 1


if __name__ == "__main__":
    raise SystemExit(main())
