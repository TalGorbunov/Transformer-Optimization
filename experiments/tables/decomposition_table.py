#!/usr/bin/env python3
"""Accuracy of several readings of the same rows, with intervals, and paired differences between readings
(CPU, numpy only). The decomposition table of the mechanism paper: T (question alone), E (evidence only),
P (plain), O (oracle two-pass), G (gated two-pass) per cell; also any other set of readings of one row set
(a bigger backbone against the 7B, position layouts against the packed read).

Input: a tab-separated cells file with the header `cell  reading  run`:
  cell     the block a row belongs to (e.g. vnbench_N64); readings are only compared inside a cell
  reading  a label (T, E, P, O, G, ...). Several lines with the same cell and reading are REPLICATES of that
           reading (the fold seeds of a fitted gate)
  run      an evaluate.py run dir, or an --output root holding one finished run (a * pattern is expanded and
           must match one). Lines starting with # are skipped.

Per cell the table gives, per reading: rows, accuracy, the 95 % percentile bootstrap interval over rows
(core.metrics.bootstrap_ci, as in every report.txt) and, with replicates, their mean and min-max (accuracy and
interval are then those of the per-row mean over replicates, on the rows every replicate has).
--differences A-B ... adds paired rows: mean(A) - mean(B) on the qids both readings have, with a paired bootstrap
interval (the same resampled qids for both; a replicated reading enters as its per-row mean) and whether the
interval excludes 0. --by-qtype adds the accuracy per task type.

Decoding is greedy, so the intervals describe the sample of rows; the spread over gate fits is the min-max column.
Anchors: none (new 2026-12, MECHANISM cell C1); pinned by tests/test_decomposition_table.py.
Usage:
  python experiments/tables/decomposition_table.py --cells outputs/mechanism/c1/cells.tsv \\
      --differences G-P O-P G-O --out outputs/mechanism/c1/DECOMPOSITION.md
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.metrics import bootstrap_ci  # noqa: E402

PAIRED_BOOTSTRAPS = 10000          # resamples of the paired difference (percentile interval)
BOOTSTRAP_SEED = 0
CELL_COLUMNS = ("cell", "reading", "run")

Correct = Dict[str, float]         # qid -> 1.0 / 0.0, or the mean over replicates


@dataclass(frozen=True)
class Reading:
    """One reading of a cell: its replicates' run dirs and, per replicate, qid -> correct and qid -> qtype."""
    name: str
    runs: List[Path]
    correct: List[Dict[str, float]]
    qtype_of: Dict[str, str]

    @property
    def per_row(self) -> Correct:
        """qid -> correctness averaged over the replicates, on the qids every replicate has."""
        shared = set(self.correct[0])
        for replicate in self.correct[1:]:
            shared &= set(replicate)
        return {qid: float(np.mean([replicate[qid] for replicate in self.correct])) for qid in sorted(shared)}

    @property
    def replicate_accuracies(self) -> List[float]:
        return [float(np.mean(list(replicate.values()))) for replicate in self.correct]


def finished_run(path_text: str) -> Path:
    """The run dir a cells line names: the path itself, or the one finished run under it / matching its pattern."""
    candidates = [Path(match) for match in sorted(glob.glob(path_text))] if "*" in path_text else [Path(path_text)]
    runs: List[Path] = []
    for candidate in candidates:
        if (candidate / "report.txt").is_file():
            runs.append(candidate)
        elif candidate.is_dir():
            runs += sorted(child for child in candidate.iterdir() if (child / "report.txt").is_file())
    if len(runs) != 1:
        raise SystemExit(f"{path_text}: expected one finished run (eval.csv + report.txt), found "
                         f"{[str(run) for run in runs]}")
    return runs[0]


def read_run(run: Path) -> Tuple[Dict[str, float], Dict[str, str]]:
    """(qid -> correct, qid -> qtype) of a run's eval.csv."""
    with open(run / "eval.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "correct" not in rows[0]:
        raise SystemExit(f"{run / 'eval.csv'}: no rows or no `correct` column")
    return {row["qid"]: float(row["correct"]) for row in rows}, {row["qid"]: row["qtype"] for row in rows}


def read_cells(path: Path) -> Dict[str, Dict[str, Reading]]:
    """cell -> reading name -> Reading, in the file's order."""
    if not path.is_file():
        raise SystemExit(f"no cells file {path}")
    with open(path, newline="") as handle:
        lines = [line for line in handle if line.strip() and not line.startswith("#")]
    rows = list(csv.DictReader(lines, delimiter="\t"))
    if not rows or tuple(rows[0].keys()) != CELL_COLUMNS:
        raise SystemExit(f"{path}: expected the tab-separated header {CELL_COLUMNS}")
    cells: Dict[str, Dict[str, Reading]] = {}
    for row in rows:
        run = finished_run(row["run"].strip())
        correct, qtype_of = read_run(run)
        readings = cells.setdefault(row["cell"].strip(), {})
        name = row["reading"].strip()
        if name in readings:
            earlier = readings[name]
            readings[name] = Reading(name, earlier.runs + [run], earlier.correct + [correct],
                                     {**earlier.qtype_of, **qtype_of})
        else:
            readings[name] = Reading(name, [run], [correct], qtype_of)
    return cells


def paired_difference(a: Correct, b: Correct, n_boot: int = PAIRED_BOOTSTRAPS, seed: int = BOOTSTRAP_SEED
                      ) -> Tuple[float, float, float, int]:
    """(mean(a) - mean(b), interval low, interval high, rows) on the qids both have; the bootstrap resamples the
    qids once for both readings (percentile interval, 95 %)."""
    shared = sorted(set(a) & set(b))
    if not shared:
        return float("nan"), float("nan"), float("nan"), 0
    gaps = np.array([a[qid] - b[qid] for qid in shared], dtype=np.float64)
    rng = np.random.RandomState(seed)
    means = gaps[rng.randint(0, gaps.size, size=(n_boot, gaps.size))].mean(axis=1)
    return float(gaps.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), len(shared)


def reading_line(reading: Reading) -> str:
    per_row = reading.per_row
    values = list(per_row.values())
    low, high = bootstrap_ci(values)
    replicates = reading.replicate_accuracies
    spread = ""
    if len(replicates) > 1:
        spread = (f"{np.mean(replicates):.3f} ({min(replicates):.3f}-{max(replicates):.3f}; "
                  f"{len(replicates)} replicates)")
    return f"| {reading.name} | {len(values)} | {np.mean(values):.3f} | [{low:.3f}, {high:.3f}] | {spread} |"


def difference_line(pair: str, readings: Dict[str, Reading]) -> Optional[str]:
    """The table row of `A-B`; None when the cell lacks one of the two readings."""
    first, _, second = pair.partition("-")
    if first not in readings or second not in readings:
        return None
    mean, low, high, rows = paired_difference(readings[first].per_row, readings[second].per_row)
    excludes_zero = "yes" if (low > 0 or high < 0) else "no"
    return f"| {first} - {second} | {rows} | {mean:+.3f} | [{low:+.3f}, {high:+.3f}] | {excludes_zero} |"


def qtype_lines(readings: Dict[str, Reading]) -> List[str]:
    names = list(readings)
    qtypes = sorted({qtype for reading in readings.values() for qtype in reading.qtype_of.values()})
    lines = ["", "| qtype | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for qtype in qtypes:
        cells = []
        for name in names:
            reading = readings[name]
            values = [value for qid, value in reading.per_row.items() if reading.qtype_of[qid] == qtype]
            cells.append(f"{np.mean(values):.2f} ({len(values)})" if values else "—")
        lines.append(f"| {qtype} | " + " | ".join(cells) + " |")
    return lines


def cell_block(cell: str, readings: Dict[str, Reading], differences: Sequence[str], by_qtype: bool) -> List[str]:
    lines = [f"## {cell}", "", "| reading | rows | accuracy | 95 % interval | replicates: mean (min-max) |",
             "|---|---|---|---|---|"]
    lines += [reading_line(reading) for reading in readings.values()]
    paired = [line for line in (difference_line(pair, readings) for pair in differences) if line is not None]
    if paired:
        lines += ["", "| difference (paired) | rows | mean | 95 % interval | excludes 0 |", "|---|---|---|---|---|"]
        lines += paired
    if by_qtype:
        lines += qtype_lines(readings)
    lines += ["", "Runs: " + "; ".join(f"{reading.name} = " + ", ".join(f"`{run}`" for run in reading.runs)
                                      for reading in readings.values()), ""]
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", type=Path, required=True, help="tab-separated file: cell, reading, run")
    parser.add_argument("--differences", nargs="*", default=[], help="paired differences as A-B (reading names)")
    parser.add_argument("--by-qtype", action="store_true", help="add the accuracy per task type")
    parser.add_argument("--title", default="Readings of the same rows", help="the table's heading")
    parser.add_argument("--out", type=Path, default=None, help="markdown file to write (default: print only)")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    bad = [pair for pair in args.differences if pair.count("-") != 1 or not all(pair.split("-"))]
    if bad:
        raise SystemExit(f"--differences takes A-B pairs of reading names; got {bad}")
    cells = read_cells(args.cells)
    lines = [f"# {args.title}", "",
             f"Cells file `{args.cells}`. Intervals: 95 % percentile bootstrap over rows (2,000 resamples per reading; "
             f"{PAIRED_BOOTSTRAPS:,} paired resamples of the same qids per difference). Decoding is greedy.", ""]
    for cell, readings in cells.items():
        lines += cell_block(cell, readings, args.differences, args.by_qtype)
    text = "\n".join(lines)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
