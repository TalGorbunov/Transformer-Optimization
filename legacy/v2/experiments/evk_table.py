"""Evidence-only (oracle two-pass) accuracy by k and by reader size on VNBench planted N=64: the 3B and 32B read the
7B's oracle kept sets (--kept-from), the 7B its own oracle two-pass. k = frames read (n_evid of the oracle set).
Example: python experiments/evk_table.py > outputs/scaleup/vnbench/EVK_BY_SIZE_N64.md
"""
from __future__ import annotations

import csv
import glob
import os
from collections import defaultdict
from typing import Dict, List, Optional

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = f"{REPO}/outputs/scaleup/vnbench"
RUNS = {
    "3B": f"{V}/qwen2.5-vl-3b/s4_method/native_mp151200/planted_N64/twopass_read7b_oracle/2*/eval.csv",
    "7B": f"{V}/qwen2.5-vl-7b/s4_method/native_mp151200/planted_N64/twopass_oracle/2*/eval.csv",
    "32B": f"{V}/qwen2.5-vl-32b/s4_method/native_mp151200/planted_N64/twopass_read7b_oracle/2*/eval.csv",
    "7B plain N=64": f"{V}/qwen2.5-vl-7b/s1_eval/native_mp151200/planted_N64/plain/2*/eval.csv",
}
COUNT = ("cnt_edit1", "cnt_insert1", "cnt_edit2")
ORDER = ["ret_edit1", "ret_insert1", "ret_insert2", "ord_edit1", "ord_insert1", "ord_insert2", "cnt_edit1", "cnt_insert1", "cnt_edit2"]


def load(pattern: str) -> Optional[Dict[str, dict]]:
    hits = sorted(p for p in glob.glob(pattern) if os.path.getsize(p) > 0)
    if not hits:
        return None
    with open(hits[-1], newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {r["qid"]: r for r in rows}


def acc(rows: List[dict]) -> str:
    return "—" if not rows else f"{sum(int(r['correct']) for r in rows) / len(rows):.3f} ({len(rows)})"


def main() -> None:
    data = {name: load(p) for name, p in RUNS.items()}
    sizes = [s for s in ("3B", "7B", "32B", "7B plain N=64") if data[s] is not None]
    ref = data["7B"]
    common = set(ref)
    for s in sizes:
        common &= set(data[s])
    print(f"common rows across {sizes}: {len(common)}\n")
    kof = {q: int(ref[q]["n_evid"]) for q in common}
    print("| rows | " + " | ".join(sizes) + " |")
    print("|---|" + "---|" * len(sizes))
    print("| ALL | " + " | ".join(acc([data[s][q] for q in common]) for s in sizes) + " |")
    for t in ORDER:
        qs = [q for q in common if ref[q]["qtype"] == t]
        print(f"| {t} | " + " | ".join(acc([data[s][q] for q in qs]) for s in sizes) + " |")
    print("\nby k, all tasks\n")
    print("| k | " + " | ".join(sizes) + " |")
    print("|---|" + "---|" * len(sizes))
    for k in range(1, 7):
        qs = [q for q in common if kof[q] == k]
        print(f"| k={k} | " + " | ".join(acc([data[s][q] for q in qs]) for s in sizes) + " |")
    print("\nby k, counting tasks only (cnt_edit1 + cnt_insert1; cnt_edit2 excluded = perception wall)\n")
    print("| k | " + " | ".join(sizes) + " |")
    print("|---|" + "---|" * len(sizes))
    for k in range(1, 7):
        qs = [q for q in common if kof[q] == k and ref[q]["qtype"] in ("cnt_edit1", "cnt_insert1")]
        print(f"| k={k} | " + " | ".join(acc([data[s][q] for q in qs]) for s in sizes) + " |")
    for t in ("cnt_edit1", "cnt_insert1", "cnt_edit2"):
        print(f"\nby k, {t}\n")
        print("| k | " + " | ".join(sizes) + " |")
        print("|---|" + "---|" * len(sizes))
        for k in range(1, 7):
            qs = [q for q in common if kof[q] == k and ref[q]["qtype"] == t]
            print(f"| k={k} | " + " | ".join(acc([data[s][q] for q in qs]) for s in sizes) + " |")


if __name__ == "__main__":
    main()
