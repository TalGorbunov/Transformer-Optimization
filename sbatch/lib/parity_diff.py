#!/usr/bin/env python3
"""Row-for-row comparison of two evaluate.py run dirs made by sbatch/parity.sbatch (side A = legacy/v3, side B = the
repo root, same rows, same GPU, same job), plus an aggregate check of side A against a stored anchor run.

A and B must agree on (qid, raw, pred, kept) for every row: one job on one GPU removes the bf16 drift across GPU
types that makes stored anchors unmatchable row for row (job 159293 reproduced 0.515 with 16 rows flipped). The
stored run is compared on (qid, pred, correct, kept) for the rows both have, and side A's accuracy must fall inside
the stored run's bootstrap interval on those rows.

Prints one markdown block per call and exits 1 when A and B differ (the aggregate check never fails the job: it is
reported).
Usage:
  python sbatch/lib/parity_diff.py --cell mmred_seq8_plain --a <run dir A> --b <run dir B> [--stored <eval.csv>]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Sequence

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.metrics import bootstrap_ci  # noqa: E402

ROW_KEYS = ("qid", "raw", "pred", "kept")              # what A and B must share, row for row
STORED_KEYS = ("pred", "correct", "kept")              # what a stored run can be compared on (its schema drifted)
MAX_SHOWN = 10                                         # differing rows printed per comparison


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cell", required=True, help="name printed in the report")
    parser.add_argument("--a", type=Path, required=True, help="side A: --output of the legacy/v3 run (holds one run dir)")
    parser.add_argument("--b", type=Path, required=True, help="side B: --output of the root run (holds one run dir)")
    parser.add_argument("--stored", type=Path, default=None, help="eval.csv of the stored anchor run (aggregate check)")
    return parser


def read_eval(output: Path) -> List[Dict[str, str]]:
    """The rows of the one eval.csv under an evaluate.py --output dir."""
    found = sorted(output.glob("*/eval.csv"))
    if len(found) != 1:
        raise SystemExit(f"expected one run dir with eval.csv under {output}, found {len(found)}")
    with found[0].open(newline="") as handle:
        return list(csv.DictReader(handle))


def differing_rows(rows_a: Sequence[Dict[str, str]], rows_b: Sequence[Dict[str, str]], keys: Sequence[str]) -> List[str]:
    """One line per position where the two runs disagree on any of `keys` (a missing column reads as '')."""
    lines = []
    for index, (row_a, row_b) in enumerate(zip(rows_a, rows_b)):
        for key in keys:
            if row_a.get(key, "") != row_b.get(key, ""):
                lines.append(f"row {index} qid {row_a.get('qid')}: {key} A={row_a.get(key, '')!r} B={row_b.get(key, '')!r}")
    return lines


def accuracy(rows: Sequence[Dict[str, str]]) -> float:
    return sum(int(row["correct"]) for row in rows) / max(1, len(rows))


def stored_lines(rows_a: Sequence[Dict[str, str]], stored_path: Path) -> List[str]:
    """Side A against the stored anchor on the rows both have: agreement per key and the interval check."""
    with stored_path.open(newline="") as handle:
        stored = {row["qid"]: row for row in csv.DictReader(handle)}
    shared = [row for row in rows_a if row["qid"] in stored]
    if not shared:
        return [f"- stored `{stored_path}`: no shared qids"]
    lines = [f"- stored `{stored_path}`: {len(shared)} shared rows"]
    for key in STORED_KEYS:
        if key not in stored[shared[0]["qid"]]:
            lines.append(f"  - `{key}`: not a column of the stored run")
            continue
        same = sum(row.get(key, "") == stored[row["qid"]][key] for row in shared)
        lines.append(f"  - `{key}` equal on {same}/{len(shared)} rows")
    stored_flags = [bool(int(stored[row["qid"]]["correct"])) for row in shared]
    low, high = bootstrap_ci(stored_flags)
    acc_a = accuracy(shared)
    verdict = "inside" if low <= acc_a <= high else "OUTSIDE"
    lines.append(f"  - accuracy on the shared rows: A {acc_a:.3f}, stored {sum(stored_flags) / len(stored_flags):.3f} "
                 f"[{low:.3f}, {high:.3f}] -> A is {verdict} the stored interval")
    return lines


def main() -> int:
    args = build_parser().parse_args()
    rows_a, rows_b = read_eval(args.a), read_eval(args.b)
    lines = [f"### {args.cell}", f"- A `{args.a}`: {len(rows_a)} rows, acc {accuracy(rows_a):.4f}",
             f"- B `{args.b}`: {len(rows_b)} rows, acc {accuracy(rows_b):.4f}"]
    diffs = differing_rows(rows_a, rows_b, ROW_KEYS)
    if len(rows_a) != len(rows_b):
        diffs.insert(0, f"row counts differ: A {len(rows_a)}, B {len(rows_b)}")
    identical = not diffs
    lines.append(f"- A vs B on {ROW_KEYS}: " + ("IDENTICAL" if identical else f"{len(diffs)} DIFFERENCES"))
    lines += [f"  - {line}" for line in diffs[:MAX_SHOWN]]
    if args.stored is not None:
        lines += stored_lines(rows_a, args.stored)
    print("\n".join(lines) + "\n", flush=True)
    return 0 if identical else 1


if __name__ == "__main__":
    raise SystemExit(main())
