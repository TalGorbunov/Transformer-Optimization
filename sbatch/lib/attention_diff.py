#!/usr/bin/env python3
"""Compare two probe_attention.py run dirs made by sbatch/parity_attention.sbatch (side A = legacy/v3, the q_proj /
k_proj + M-RoPE recomputation; side B = the repo root, core.attention.AttentionRows; same rows, same GPU, same job):
restructure step R10's GPU proof.

  samples.csv     must be equal row for row: the forward is the same in both, only the way a row of attention weights
                  is read out differs, so margins and first-token predictions cannot move.
  mass.csv        per (qid, layer, head): evid_mass, nonevid_mass, other_mass must agree within --tolerance. They are
                  not bit-equal: side A rotates the float32 copies of the projections, side B reads the bf16 tensors
                  the kernel received.
  block_mass.csv  per (qid, layer, head, block): the same tolerance (skipped when a side has no rows).

Prints one markdown block and exits 1 when the two sides hold different rows, samples.csv differs, or a mass differs
by more than the tolerance.
Usage:
  python sbatch/lib/attention_diff.py --a <output root A> --b <output root B> [--tolerance 2e-3]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

MASS_KEYS = ("qid", "layer", "head")
MASS_COLUMNS = ("evid_mass", "nonevid_mass", "other_mass")
BLOCK_KEYS = ("qid", "layer", "head", "block")
BLOCK_COLUMNS = ("mass",)
DEFAULT_TOLERANCE = 2e-3              # the restructure plan's stop rule for R10: per-head mass differs > 2e-3

Table = Dict[Tuple[str, ...], Tuple[float, ...]]


def single_run_dir(root: Path) -> Path:
    """The one run dir under an --output root (the one that holds mass.csv)."""
    runs = sorted(child for child in root.iterdir() if (child / "mass.csv").is_file())
    if len(runs) != 1:
        raise SystemExit(f"{root}: expected one run dir with mass.csv, found {[run.name for run in runs]}")
    return runs[0]


def read_table(path: Path, keys: Sequence[str], columns: Sequence[str]) -> Table:
    with open(path, newline="") as handle:
        return {tuple(row[key] for key in keys): tuple(float(row[column]) for column in columns)
                for row in csv.DictReader(handle)}


def compare_tables(name: str, a: Table, b: Table, columns: Sequence[str], tolerance: float) -> Tuple[bool, List[str]]:
    """(within tolerance, report lines) for one csv of the two sides."""
    if a.keys() != b.keys():
        only_a, only_b = len(a.keys() - b.keys()), len(b.keys() - a.keys())
        return False, [f"- `{name}`: the sides hold different rows ({only_a} only in A, {only_b} only in B)"]
    lines, within = [], True
    for index, column in enumerate(columns):
        gaps = [abs(a[key][index] - b[key][index]) for key in a]
        largest = max(gaps) if gaps else 0.0
        over = sum(gap > tolerance for gap in gaps)
        mean = sum(gaps) / len(gaps) if gaps else 0.0
        within = within and over == 0
        lines.append(f"- `{name}` {column}: {len(gaps)} values, max |A - B| {largest:.2e}, mean {mean:.2e}, "
                     f"{over} over {tolerance:g}")
    return within, lines


def samples_equal(a_dir: Path, b_dir: Path) -> Tuple[bool, str]:
    with open(a_dir / "samples.csv", newline="") as handle:
        a_rows = list(csv.reader(handle))
    with open(b_dir / "samples.csv", newline="") as handle:
        b_rows = list(csv.reader(handle))
    differing = sum(row_a != row_b for row_a, row_b in zip(a_rows, b_rows)) + abs(len(a_rows) - len(b_rows))
    verdict = "IDENTICAL" if differing == 0 else f"{differing} rows differ"
    return differing == 0, f"- `samples.csv`: {len(a_rows) - 1} rows in A, {len(b_rows) - 1} in B: {verdict}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=Path, required=True, help="side A: --output of the legacy/v3 run")
    parser.add_argument("--b", type=Path, required=True, help="side B: --output of the root run")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE, help="largest allowed |A - B| of a mass")
    parser.add_argument("--cell", default="photograph", help="name printed in the report")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    a_dir, b_dir = single_run_dir(args.a), single_run_dir(args.b)
    same_samples, samples_line = samples_equal(a_dir, b_dir)
    lines = [f"### {args.cell}: A `{a_dir}` vs B `{b_dir}`", samples_line]
    within = same_samples
    for name, keys, columns in (("mass.csv", MASS_KEYS, MASS_COLUMNS), ("block_mass.csv", BLOCK_KEYS, BLOCK_COLUMNS)):
        a_table, b_table = read_table(a_dir / name, keys, columns), read_table(b_dir / name, keys, columns)
        if not a_table and not b_table:
            lines.append(f"- `{name}`: no rows on either side (skipped)")
            continue
        table_within, table_lines = compare_tables(name, a_table, b_table, columns, args.tolerance)
        within = within and table_within
        lines += table_lines
    lines.append(f"- verdict: {'WITHIN TOLERANCE' if within else 'DIFFERS'} (tolerance {args.tolerance:g})")
    print("\n".join(lines))
    return 0 if within else 1


if __name__ == "__main__":
    raise SystemExit(main())
