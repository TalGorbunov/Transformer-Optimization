"""MMReD ladder figure: plain P, two-pass oracle O and two-pass gated G against N, pooled over the three evidence-set
regimes the oracle n_read table separates (fixed k = 1, growing k, whole video) and over all 24 types. Wilson 95% CIs on
the pooled rows (50 rows per type per N, so the pooled row accuracy equals the mean of per-type accuracies). The mean
oracle k is written above the O points of the growing-k panel.

Example: python experiments/figs/ladder_fig.py --out outputs/scaleup/mmred/qwen2.5-vl-7b/s4_method/LADDER.png
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from experiments.ladder_table import FIXED_K1, NS, PLAIN, WHOLE, MMRED, Rows, load_two_pass, read_rows  # noqa: E402

GROWING = tuple(sorted(set(t.name for t in MMRED) - set(FIXED_K1) - set(WHOLE)))
PANELS = (("fixed k = 1 (7 types)", FIXED_K1), ("growing k (12 types)", GROWING),
          ("whole video, k = N (5 types)", WHOLE), ("all 24 types", tuple(sorted(t.name for t in MMRED))))
STYLE = {"P": ("plain read of all N frames", "#7f7f7f", "o"),
         "O": ("two-pass, oracle frames", "#1f77b4", "s"),
         "G": ("two-pass, L20 gate (fit on seq16 train)", "#d62728", "^")}


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, centre - half, centre + half


def pooled(rows: Rows, types: Sequence[str]) -> Tuple[float, float, float]:
    sub = [r for r in rows if r["qtype"] in types]
    return wilson(sum(int(r["correct"]) for r in sub), len(sub))


def mean_k(rows: Rows, types: Sequence[str]) -> float:
    sub = [float(r["n_read"]) for r in rows if r["qtype"] in types and r.get("n_read", "") != ""]
    return sum(sub) / len(sub)


def series(rows_by_arm: Dict[str, Dict[int, Rows]], types: Sequence[str]) -> Dict[str, Dict[int, Tuple[float, float, float]]]:
    return {arm: {N: pooled(rows, types) for N, rows in by_n.items()} for arm, by_n in rows_by_arm.items()}


def draw_panel(ax: plt.Axes, title: str, types: Sequence[str], rows_by_arm: Dict[str, Dict[int, Rows]]) -> None:
    data = series(rows_by_arm, types)
    for arm in ("P", "O", "G"):
        label, colour, marker = STYLE[arm]
        ns = sorted(data[arm])
        acc = [data[arm][N][0] for N in ns]
        lo = [data[arm][N][0] - data[arm][N][1] for N in ns]
        hi = [data[arm][N][2] - data[arm][N][0] for N in ns]
        ax.errorbar(ns, acc, yerr=[lo, hi], label=label, color=colour, marker=marker, capsize=3, linewidth=1.8, markersize=6)
    if title.startswith("growing"):
        for N in sorted(rows_by_arm["O"]):
            k = mean_k(rows_by_arm["O"][N], types)
            ax.annotate(f"k={k:.0f}", (N, data["O"][N][0]), textcoords="offset points", xytext=(0, 9), ha="center",
                        fontsize=8, color=STYLE["O"][1])
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(NS))
    ax.set_xticklabels([str(N) for N in NS])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("N (frames)")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows_by_arm = load_two_pass()
    rows_by_arm["P"] = {N: read_rows(p) for N, p in PLAIN.items() if os.path.exists(p)}
    fig, axes = plt.subplots(1, len(PANELS), figsize=(4.3 * len(PANELS), 4.2), sharey=True)
    for ax, (title, types) in zip(axes, PANELS):
        draw_panel(ax, title, types, rows_by_arm)
    axes[0].set_ylabel("exact-match accuracy")
    axes[0].legend(loc="lower left", fontsize=8, frameon=True)
    fig.suptitle("MMReD official test, frozen Qwen2.5-VL-7B: plain vs two-pass behind the oracle and behind the fitted gate "
                 "(50 rows per type per N; 95% Wilson CIs)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
