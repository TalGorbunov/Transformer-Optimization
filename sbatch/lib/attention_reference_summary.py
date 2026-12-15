#!/usr/bin/env python3
"""The verdict of restructure step R10's direct check (CPU, numpy only): read the reference.csv that
sbatch/lib/attention_reference.py wrote and say which reading of the attention rows is the model's own.

Readings per (row, layer, head, group): a = the legacy recomputation, b = core.attention.AttentionRows, e = the eager
formula on the kernel's tensors, k = the sdpa kernel itself (see attention_reference.py). k is the reference.

Rule (outputs/restructure/STATE.md, written before the run): on the values of the deciding groups (evid, nonevid;
`other` is one bf16 number near 0.9 in k, spacing 0.004, so it is reported only) where a and b differ by more than
--tolerance, b is accepted when median |b - k| <= median |a - k|.

Prints one markdown block; exits 1 when a is the closer reading (R10 is then not accepted as written).
Usage:
  python sbatch/lib/attention_reference_summary.py --run <run dir with reference.csv> [--tolerance 2e-3]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

DECIDING_GROUPS = ("evid", "nonevid")
DEFAULT_TOLERANCE = 2e-3              # the restructure plan's stop rule for R10: a per-head mass differs > 2e-3
READINGS = ("a", "b", "e", "k")
WORST_SHOWN = 12                      # lines of the "largest a - b gaps" table
FLOOR_PERCENTILE = 99.9               # how far k sits from b where a and b agree: the reference's own resolution

Table = Dict[str, np.ndarray]


def read_reference(path: Path) -> Table:
    """reference.csv as one array per column (layer, head: int; a, b, e, k: float; qid, qtype, group: str)."""
    if not path.is_file():
        raise SystemExit(f"no reference.csv at {path}")
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    table: Table = {name: np.array([row[name] for row in rows]) for name in ("qid", "qtype", "group")}
    for name in ("layer", "head"):
        table[name] = np.array([int(row[name]) for row in rows])
    for name in READINGS:
        table[name] = np.array([float(row[name]) for row in rows])
    return table


def gap(table: Table, first: str, second: str, where: np.ndarray) -> np.ndarray:
    return np.abs(table[first][where] - table[second][where])


def layer_lines(table: Table, deciding: np.ndarray, tolerance: float) -> List[str]:
    """Per layer, on the deciding groups: how far the readings sit from each other and from the kernel."""
    lines = ["", "| layer | values | max \\|a - b\\| | over tolerance | max \\|a - k\\| | max \\|b - k\\| | "
                 "max \\|e - k\\| | max \\|b - e\\| |", "|---|---|---|---|---|---|---|---|"]
    for layer in sorted(set(table["layer"].tolist())):
        where = deciding & (table["layer"] == layer)
        between = gap(table, "a", "b", where)
        lines.append(f"| L{layer} | {int(where.sum())} | {between.max():.2e} | {int((between > tolerance).sum())} | "
                     f"{gap(table, 'a', 'k', where).max():.2e} | {gap(table, 'b', 'k', where).max():.2e} | "
                     f"{np.nanmax(gap(table, 'e', 'k', where)):.2e} | {np.nanmax(gap(table, 'b', 'e', where)):.2e} |")
    return lines


def eager_note(table: Table) -> List[str]:
    """Where the eager reading is not a number (its bf16 scores are not finite), so the tables skip it there."""
    missing = np.isnan(table["e"])
    if not missing.any():
        return []
    heads = sorted(set(zip(table["layer"][missing].tolist(), table["head"][missing].tolist())))
    return ["", f"- e is not finite on {int(missing.sum())} values, all in " +
            ", ".join(f"L{layer} h{head}" for layer, head in heads) + " (left out of the e columns; a, b and k are "
            f"finite there: max |b - k| {gap(table, 'b', 'k', missing).max():.2e})"]


def flagged_lines(table: Table, flagged: np.ndarray) -> List[str]:
    """Per (layer, head) holding flagged values: which reading the kernel sides with."""
    lines = ["", "| layer | head | flagged values | median \\|a - b\\| | median \\|a - k\\| | median \\|b - k\\| | "
                 "median \\|e - k\\| | b closer to k than a |", "|---|---|---|---|---|---|---|---|"]
    heads = sorted(set(zip(table["layer"][flagged].tolist(), table["head"][flagged].tolist())))
    for layer, head in heads:
        where = flagged & (table["layer"] == layer) & (table["head"] == head)
        from_a = gap(table, "a", "k", where)
        from_b = gap(table, "b", "k", where)
        lines.append(f"| L{layer} | {head} | {int(where.sum())} | {np.median(gap(table, 'a', 'b', where)):.2e} | "
                     f"{np.median(from_a):.2e} | {np.median(from_b):.2e} | "
                     f"{np.nanmedian(gap(table, 'e', 'k', where)):.2e} | "
                     f"{int((from_b < from_a).sum())}/{from_a.size} |")
    return lines


def worst_lines(table: Table, flagged: np.ndarray) -> List[str]:
    """The flagged values with the largest a - b gap, all four readings side by side."""
    lines = ["", "| qid | layer | head | group | a | b | e | k |", "|---|---|---|---|---|---|---|---|"]
    indices = np.flatnonzero(flagged)
    order = indices[np.argsort(-np.abs(table["a"][indices] - table["b"][indices]))][:WORST_SHOWN]
    for index in order:
        readings = " | ".join(f"{table[name][index]:.4f}" for name in READINGS)
        lines.append(f"| {table['qid'][index]} | L{table['layer'][index]} | {table['head'][index]} | "
                     f"{table['group'][index]} | {readings} |")
    return lines


def verdict(table: Table, flagged: np.ndarray, deciding: np.ndarray, tolerance: float) -> Tuple[int, List[str]]:
    """(exit code, lines): the rule applied to the flagged values."""
    agreeing = deciding & ~flagged
    floor = np.percentile(gap(table, "b", "k", agreeing), FLOOR_PERCENTILE)
    lines = ["", f"- where a and b agree (within {tolerance:g}), k sits within {floor:.2e} of b on "
                 f"{FLOOR_PERCENTILE} % of the values (max {gap(table, 'b', 'k', agreeing).max():.2e}): the "
                 "reference's own resolution"]
    if not flagged.any():
        return 0, lines + [f"- verdict: NOTHING FLAGGED (no deciding value differs by more than {tolerance:g})"]
    from_a = float(np.median(gap(table, "a", "k", flagged)))
    from_b = float(np.median(gap(table, "b", "k", flagged)))
    lines.append(f"- flagged values: {int(flagged.sum())}; median |a - k| {from_a:.2e}, median |b - k| "
                 f"{from_b:.2e}; b is the closer reading on "
                 f"{int((gap(table, 'b', 'k', flagged) < gap(table, 'a', 'k', flagged)).sum())} of them")
    if from_b <= from_a:
        return 0, lines + ["- verdict: B ACCEPTED (core.attention is at least as close to the kernel as the legacy "
                           "reading)"]
    return 1, lines + ["- verdict: A CLOSER (the legacy reading is closer to the kernel; R10 is not accepted as "
                       "written)"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run dir of attention_reference.py")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE, help="the a - b gap that flags a value")
    parser.add_argument("--cell", default="attention reference", help="name printed in the report")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    table = read_reference(args.run / "reference.csv")
    deciding = np.isin(table["group"], DECIDING_GROUPS)
    flagged = deciding & (np.abs(table["a"] - table["b"]) > args.tolerance)
    other = table["group"] == "other"
    lines = [f"### {args.cell}: `{args.run}`",
             f"- {len(set(table['qid'].tolist()))} rows; readings a = legacy, b = core.attention, e = eager formula, "
             "k = the sdpa kernel (reference); deciding groups: " + ", ".join(DECIDING_GROUPS)]
    lines += layer_lines(table, deciding, args.tolerance)
    lines += eager_note(table)
    if flagged.any():
        lines += flagged_lines(table, flagged)
        lines += worst_lines(table, flagged)
    lines += ["", f"- `other` (reported only; k is one bf16 number here): max |a - b| "
                  f"{gap(table, 'a', 'b', other).max():.2e}, max |a - k| {gap(table, 'a', 'k', other).max():.2e}, "
                  f"max |b - k| {gap(table, 'b', 'k', other).max():.2e}"]
    status, verdict_lines = verdict(table, flagged, deciding, args.tolerance)
    print("\n".join(lines + verdict_lines))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
