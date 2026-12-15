#!/usr/bin/env python3
"""Sprint cell D3: kept-frame accounting and the leak curve of the two-pass method (CPU, seconds).

Reads the newest eval.csv of every `s4_method/native_mp151200/<protocol>_N<N>/twopass_fold{A,B}` cell
(and `twopass_oracle`), pools the folds, and reports per N: rows, true evidence per question, false frames
per question (gate_fp), missed frames per question (gate_fn), exact-set rate, and accuracy split by the
number of leaked frames (0 / 1 / 2 / 3+) and by "a needle was missed". The leak curve is accuracy as a
function of leaked frames, pooled over N. Output: LEAK_CURVE.md + leak_curve.csv next to the cells.

Usage: python outputs/_scratch/gate_sprint_1014/leak_curve.py \
         --root outputs/scaleup/vnbench/qwen2.5-vl-7b/s4_method/native_mp151200 --out .../LEAK_CURVE.md
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

Row = Dict[str, str]


def newest_eval(cell_dir: Path) -> Path | None:
    """The newest run dir under a cell that has an eval.csv (failed first attempts leave empty dirs)."""
    candidates = sorted(p for p in cell_dir.glob("*/eval.csv"))
    return candidates[-1] if candidates else None


def load_rows(path: Path) -> List[Row]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def leak_bucket(false_frames: int) -> str:
    if false_frames >= 3:
        return "3+"
    return str(false_frames)


def gate_count(row: Row, key: str) -> int:
    """gate_fp / gate_fn are blank on oracle-gate rows (the oracle has no false or missed frames)."""
    value = row.get(key, "")
    return int(value) if value not in ("", None) else 0


def summarise(rows: List[Row]) -> Dict[str, float]:
    n = len(rows)
    if n == 0:
        return {}
    fp = [gate_count(r, "gate_fp") for r in rows]
    fn = [gate_count(r, "gate_fn") for r in rows]
    evid = [int(r["n_evid"]) for r in rows]
    correct = [int(r["correct"]) for r in rows]
    exact = [1 if (a == 0 and b == 0) else 0 for a, b in zip(fp, fn)]
    out = {
        "rows": n,
        "true_per_q": sum(evid) / n,
        "false_per_q": sum(fp) / n,
        "missed_per_q": sum(fn) / n,
        "exact_set": sum(exact) / n,
        "acc": sum(correct) / n,
        "acc_exact": _mean([c for c, e in zip(correct, exact) if e == 1]),
        "acc_missed": _mean([c for c, b in zip(correct, fn) if b > 0]),
    }
    for bucket in ("0", "1", "2", "3+"):
        sel = [c for c, a, b in zip(correct, fp, fn) if b == 0 and leak_bucket(a) == bucket]
        out[f"acc_leak{bucket}"] = _mean(sel)
        out[f"n_leak{bucket}"] = len(sel)
    return out


def _mean(values: List[int]) -> float:
    return sum(values) / len(values) if values else float("nan")


def collect(root: Path, protocol: str, cells: Tuple[str, ...]) -> Dict[int, List[Row]]:
    by_n: Dict[int, List[Row]] = defaultdict(list)
    for n_dir in sorted(root.glob(f"{protocol}_N*")):
        n_frames = int(n_dir.name.split("_N")[1])
        for cell in cells:
            path = newest_eval(n_dir / cell)
            if path is None:
                continue
            by_n[n_frames].extend(load_rows(path))
    return by_n


def fmt(v: float, digits: int = 3) -> str:
    return "" if v != v else f"{v:.{digits}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="the native_mp151200 directory of s4_method")
    ap.add_argument("--out", type=Path, required=True, help="markdown table path; a .csv twin is written next to it")
    args = ap.parse_args()
    arms = {
        "fitted gate (folds A+B)": ("twopass_foldA", "twopass_foldB"),
        "oracle gate": ("twopass_oracle",),
        "fitted gate, uniform grid": ("twopass_foldA", "twopass_foldB"),
    }
    lines = ["# Kept-frame accounting and leak curve (sprint D3, 2026-10-14)", "",
             "Per question: true = labelled evidence frames, false = kept non-evidence frames (gate_fp), missed = "
             "dropped evidence frames (gate_fn); exact = no false and no missed. acc_leakK = accuracy of rows with K "
             "false frames and nothing missed.", ""]
    csv_rows = []
    for arm_name, cells in arms.items():
        protocol = "uniform" if "uniform" in arm_name else "planted"
        by_n = collect(args.root, protocol, cells)
        if not by_n:
            continue
        lines += [f"## {arm_name} ({protocol})", "",
                  "| N | rows | true/q | false/q | missed/q | exact set | acc | acc exact | acc 1 leak (n) | acc 2 leaks (n) | acc 3+ leaks (n) | acc missed |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        pooled: List[Row] = []
        for n_frames in sorted(by_n):
            s = summarise(by_n[n_frames])
            pooled.extend(by_n[n_frames])
            lines.append(f"| {n_frames} | {s['rows']} | {fmt(s['true_per_q'], 2)} | {fmt(s['false_per_q'], 2)} | {fmt(s['missed_per_q'], 2)} | "
                         f"{fmt(s['exact_set'])} | {fmt(s['acc'])} | {fmt(s['acc_exact'])} | {fmt(s['acc_leak1'])} ({s['n_leak1']}) | "
                         f"{fmt(s['acc_leak2'])} ({s['n_leak2']}) | {fmt(s['acc_leak3+'])} ({s['n_leak3+']}) | {fmt(s['acc_missed'])} |")
            csv_rows.append({"arm": arm_name, "N": n_frames, **s})
        s = summarise(pooled)
        lines.append(f"| pooled | {s['rows']} | {fmt(s['true_per_q'], 2)} | {fmt(s['false_per_q'], 2)} | {fmt(s['missed_per_q'], 2)} | "
                     f"{fmt(s['exact_set'])} | {fmt(s['acc'])} | {fmt(s['acc_exact'])} | {fmt(s['acc_leak1'])} ({s['n_leak1']}) | "
                     f"{fmt(s['acc_leak2'])} ({s['n_leak2']}) | {fmt(s['acc_leak3+'])} ({s['n_leak3+']}) | {fmt(s['acc_missed'])} |")
        csv_rows.append({"arm": arm_name, "N": "pooled", **s})
        lines += ["", "Per task, pooled over N (acc exact | acc with >= 1 leak | false/q):", ""]
        by_task: Dict[str, List[Row]] = defaultdict(list)
        for r in pooled:
            by_task[r["qtype"]].append(r)
        lines += ["| task | rows | false/q | exact set | acc exact | acc >=1 leak (n) | acc missed (n) |", "|---|---|---|---|---|---|---|"]
        for task in sorted(by_task):
            rows = by_task[task]
            s = summarise(rows)
            leaked = [int(r["correct"]) for r in rows if gate_count(r, "gate_fp") > 0 and gate_count(r, "gate_fn") == 0]
            missed = [int(r["correct"]) for r in rows if gate_count(r, "gate_fn") > 0]
            lines.append(f"| {task} | {s['rows']} | {fmt(s['false_per_q'], 2)} | {fmt(s['exact_set'])} | {fmt(s['acc_exact'])} | "
                         f"{fmt(_mean(leaked))} ({len(leaked)}) | {fmt(_mean(missed))} ({len(missed)}) |")
        lines.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    if csv_rows:
        keys = list(csv_rows[0].keys())
        with args.out.with_suffix(".csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in csv_rows:
                w.writerow(r)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
