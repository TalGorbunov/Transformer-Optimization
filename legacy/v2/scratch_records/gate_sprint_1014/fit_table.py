#!/usr/bin/env python3
"""Sprint E1: markdown tables from gate_fit.py result files.

  --mode layers : one row per layer (the layer sweep): acc, bal acc, AUC, recall@spec95 / 99, specificity, n
  --mode tasks  : one row per task (and per task@N) at --layer: the per-task table (e.g. the MINERVA relational row)
Several --json files are stacked under their own heading. Usage:
  python fit_table.py --mode layers --json fits/layers28_fold2_N16.json --out fits/LAYER_SWEEP.md
  python fit_table.py --mode tasks --layer 20 --json s2_fit/planted_N16_5fold.json --out s2_fit/PROBE.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

COLUMNS = ("acc", "bal_acc", "auc", "recall", "specificity", "recall@spec95", "recall@spec99", "n")


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return "" if value != value else f"{value:.3f}"
    return "" if value is None else str(value)


def layer_rows(result: Dict[str, Any]) -> List[str]:
    rows = []
    for cell in result["cells"]:
        if cell.get("features") in ("position", "judge"):
            continue
        a = cell["test"].get("all", {})
        rows.append(f"| {cell['layer']} | {cell['fit']} | {cell.get('model', 'logistic')} | " + " | ".join(fmt(a.get(c)) for c in COLUMNS) + " |")
    return rows


def task_rows(result: Dict[str, Any], layer: int) -> List[str]:
    rows = []
    for cell in result["cells"]:
        if str(cell["layer"]) != str(layer) or cell.get("features") in ("position", "judge"):
            continue
        for name, a in cell["test"].items():
            rows.append(f"| {name} | {cell['fit']} | " + " | ".join(fmt(a.get(c)) for c in COLUMNS) + " |")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", nargs="+", type=Path, required=True)
    ap.add_argument("--mode", choices=("layers", "tasks"), required=True)
    ap.add_argument("--layer", type=int, default=20, help="--mode tasks: the layer whose per-task cells are listed")
    ap.add_argument("--title", default="gate_fit results")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    lines = [f"# {args.title}", ""]
    for path in args.json:
        if not path.exists():
            lines += [f"## `{path}`: missing", ""]
            continue
        result = json.loads(path.read_text())
        lines += [f"## `{path}` (mode {result.get('mode')}, head {result.get('model', 'logistic')})", ""]
        if args.mode == "layers":
            lines += ["| layer | fit | head | " + " | ".join(COLUMNS) + " |", "|---" * (3 + len(COLUMNS)) + "|"]
            lines += layer_rows(result)
        else:
            lines += [f"Per-task cells at layer {args.layer}.", "",
                      "| cell | fit | " + " | ".join(COLUMNS) + " |", "|---" * (2 + len(COLUMNS)) + "|"]
            lines += task_rows(result, args.layer)
        lines.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
