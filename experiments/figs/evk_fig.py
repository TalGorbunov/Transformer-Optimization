"""Figure: evidence-only accuracy vs k for three reader sizes (oracle kept sets, VNBench planted N=64) beside the 7B dense read.
Example: python experiments/figs/evk_fig.py --out outputs/scaleup/vnbench/EVK_BY_SIZE_N64.png
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V = f"{REPO}/outputs/scaleup/vnbench"
RUNS = {
    "3B, evidence frames only": f"{V}/qwen2.5-vl-3b/s4_method/native_mp151200/planted_N64/twopass_read7b_oracle/2*/eval.csv",
    "7B, evidence frames only": f"{V}/qwen2.5-vl-7b/s4_method/native_mp151200/planted_N64/twopass_oracle/2*/eval.csv",
    "32B, evidence frames only": f"{V}/qwen2.5-vl-32b/s4_method/native_mp151200/planted_N64/twopass_read7b_oracle/2*/eval.csv",
    "7B, all 64 frames (dense)": f"{V}/qwen2.5-vl-7b/s1_eval/native_mp151200/planted_N64/plain/2*/eval.csv",
}
STYLE = {"3B, evidence frames only": ("#b07d2a", "o", "-"), "7B, evidence frames only": ("#1b1b1b", "s", "-"),
         "32B, evidence frames only": ("#2b6ca3", "D", "-"), "7B, all 64 frames (dense)": ("#d9622b", "s", "--")}
OUT_DEFAULT = os.path.join(REPO, "outputs", "scaleup", "vnbench", "EVK_BY_SIZE_N64.png")


def load(pattern):
    path = sorted(p for p in glob.glob(pattern) if os.path.getsize(p) > 0)[-1]
    with open(path, newline="") as fh:
        return {r["qid"]: r for r in csv.DictReader(fh)}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def curve(rows_by_qid, ref, select):
    out = []
    for k in range(1, 7):
        qs = [q for q in ref if int(ref[q]["n_evid"]) == k and select(ref[q])]
        n = len(qs)
        c = sum(int(rows_by_qid[q]["correct"]) for q in qs)
        out.append((k, n, *wilson(c, n)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT_DEFAULT, help="PNG path")
    args = parser.parse_args()
    data = {name: load(p) for name, p in RUNS.items()}
    ref = data["7B, evidence frames only"]
    panels = [("all nine tasks", lambda r: True), ("counting tasks (cnt_edit1 + cnt_insert1)", lambda r: r["qtype"] in ("cnt_edit1", "cnt_insert1"))]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, (title, sel) in zip(axes, panels):
        for name, rows in data.items():
            col, mk, ls = STYLE[name]
            pts = curve(rows, ref, sel)
            ks = [p[0] for p in pts]
            acc = [p[2] for p in pts]
            lo = [p[2] - p[3] for p in pts]
            hi = [p[4] - p[2] for p in pts]
            ax.errorbar(ks, acc, yerr=[lo, hi], color=col, marker=mk, ls=ls, lw=1.8, ms=5, capsize=2, label=name)
        ns = [p[1] for p in curve(ref, ref, sel)]
        ax.set_xticks(range(1, 7))
        ax.set_xticklabels([f"{k}\n(n={n})" for k, n in zip(range(1, 7), ns)], fontsize=8)
        ax.set_xlabel("k = evidence frames the question needs")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.03)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("accuracy")
    axes[1].legend(fontsize=8, loc="lower left", frameon=False)
    fig.suptitle("The k-wall moves with the reader; the N-wall does not need it: VNBench planted N=64, same oracle frames for every reader", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
