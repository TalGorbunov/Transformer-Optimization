#!/usr/bin/env python3
"""DIAG figure set (docs/DIAGNOSTICS_2026-09-22.md §3): F1..F10 from CSV/JSON, CPU only.

Usage:
  python experiments/figs/diag_fig.py all-available [--fits outputs/diag/fits] [--out outputs/diag/fig]
  subcommands: f1 f4 f10 all-available   (--qtype / --layer narrow the JSON-driven ones)

Inputs, written by the D1 fitter (experiments/diag_fit.py) under <fits>/:
  alpha.json      {"cells":[{qtype, arm, cond, model, layer, locus ∈ final|slot_t, N[], median[], iqr_lo[], iqr_hi[], n[],
                   alpha, r2, ci, floors{ctrl|perm|replay:{median,max,per_N}}, by_gold, by_position}]}        -> F1, F4
  margins.json    {"cells":[{qtype, arm, cond, N[], margin_median[], iqr_lo[], iqr_hi[], accuracy[], flip_changes_answer[],
                   noise_floor[], n[]}]}                                                                        -> F10
A missing input prints "inputs missing" and the figure is skipped — nothing is invented. The D2 / D3 figures (F2, F3,
F7) and the legacy-data figures (F5, F8) live only in legacy/v2/experiments/figs/diag_fig.py.

Arms (frozen model, official rows): plain = the DEPLOYED layout (images then question) = "deployed read";
qfirst = question-first read; fenced + locus slot_t = the per-frame FACT ("fenced fact"); fenced + locus final =
the frozen fenced read (sits at the floor; never a main series); gated + final = "gated read".

Every figure -> <out>/<name>.png (200 dpi) + .pdf + .csv (every plotted number) + one ABOUT line in <out>/README.md.
Design rules (Tal): the title is the claim; <= 4 series; one legend; N on a log2 x-axis (8..128); colors fixed
across the set; bf16 floor = light grey band; train window (N <= 16) shaded; exponents printed on the line;
official-vs-legacy regime named in the footer.
Palette note: grey<->green is DeltaE 5.7 under deutan (validated), so every series also carries a marker shape,
a printed value/exponent and a legend entry — identity is never color-alone.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT_DEFAULT = REPO / "outputs/diag/fig"
FITS_DEFAULT = REPO / "outputs/diag/fits"

NS = [8, 16, 32, 64, 128]
TRAIN_MAX = 16
COL = dict(frozen="#8a8f96", plain="#8a8f96", qfirst="#5c6570", fenced="#1f9a6b", trained="#e0602a", gated="#2f6fd6",
           sink="#b48a2e", ink="#1c1e21", muted="#6b6f75", grid="#e4e6e9", floor="#e9eaec", train="#f3f3f0", surface="white")
MARK = dict(frozen="o", plain="o", qfirst="v", fenced="s", trained="^", gated="D")
# the four series of the frozen-model ladder: (arm, locus in alpha.json, legend label)
SERIES = [("plain", "final", "deployed read"), ("qfirst", "final", "question-first read"),
          ("fenced", "slot_t", "fenced fact"), ("gated", "final", "gated read")]
LABEL = {arm: lab for arm, _, lab in SERIES}
# where a series is a question type rather than an arm (F3, F7b, F10 panels): its own hue + marker, never the arm palette
QCOL = dict(char_at_frame="#7b4fb3", steps_in_room="#c2452d", where_spend="#2a7f9e")
QMARK = dict(char_at_frame="o", steps_in_room="s", where_spend="^")
QLAB = dict(char_at_frame="char_at_frame (needle, k = 1)", steps_in_room="steps_in_room (count)",
            where_spend="where_spend (count control)")
NIAH = ["first_app", "final_app", "char_on_char_first_app", "char_on_char_final_app", "char_at_frame",
        "first_at_room", "last_at_room", "room_on_char_first_app", "room_on_char_final_app", "room_at_frame",
        "char_on_char_at_frame", "n_room_on_char_first_app", "n_room_on_char_final_app", "n_char_at_frame", "n_empty"]
DC = ["room_empty", "where_spend", "crowded_room", "who_spend", "spend_alone", "spend_together", "steps_in_room",
      "rooms_visited", "crowd_count"]
OFFICIAL = "official MMReD test rows (HF ef1e43ce/mmred, native 512 px, paper prompt), frozen Qwen2.5-VL-7B nf4"


# ----------------------------------------------------------------------------- shared style & helpers
def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",          # its digits are tabular (equal width) by default
        "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": COL["muted"], "axes.linewidth": 0.8, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": COL["grid"], "grid.linewidth": 0.7, "grid.linestyle": "-",
        "xtick.color": COL["muted"], "ytick.color": COL["muted"], "axes.labelcolor": COL["ink"],
        "text.color": COL["ink"], "lines.linewidth": 2, "lines.markersize": 6, "lines.markeredgewidth": 1.2,
        "lines.markeredgecolor": COL["surface"], "figure.facecolor": COL["surface"],
        "savefig.facecolor": COL["surface"], "pdf.fonttype": 42, "figure.dpi": 100,
    })


def claim(fig, text: str, sub: str | None = None, y: float = 0.985) -> None:
    """The title is the claim: bold, left, wrapped to the figure width; subtitle in muted ink below it."""
    lines = textwrap.wrap(text, width=int(fig.get_figwidth() * 10.5))   # ~10.5 bold 11-pt chars per inch
    lh = 11 * 1.3 / 72 / fig.get_figheight()                   # one 11-pt line as a figure fraction
    fig.text(0.01, y, "\n".join(lines), ha="left", va="top", fontsize=11, fontweight="bold", color=COL["ink"])
    if sub:
        fig.text(0.01, y - lh * len(lines) - 0.004, sub, ha="left", va="top", fontsize=8.5, color=COL["muted"])


def footer(fig, text: str) -> None:
    fig.text(0.01, 0.008, text, ha="left", va="bottom", fontsize=7.2, color=COL["muted"], wrap=True)


def xlog2(ax, ns=NS) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlim(ns[0] / 1.25, ns[-1] * 1.25)
    ax.set_xlabel("N (frames in context)")
    ax.tick_params(axis="x", which="minor", bottom=False)


def shade_train(ax) -> None:
    lo = ax.get_xlim()[0]
    ax.axvspan(lo, TRAIN_MAX * math.sqrt(2), color=COL["train"], zorder=0, lw=0)
    ax.text(lo * 1.05, 0.98, f"train N ≤ {TRAIN_MAX}", transform=ax.get_xaxis_transform(), ha="left", va="top",
            fontsize=7.5, color=COL["muted"])


def floor_band(ax, hi: float, lo: float = 0.0, label: str = "bf16 floor") -> None:
    if hi is None or not np.isfinite(hi) or hi <= lo:
        return
    ax.axhspan(lo, hi, color=COL["floor"], zorder=0, lw=0)
    ax.text(ax.get_xlim()[1] / 1.03, hi, label, ha="right", va="top", fontsize=7.5, color=COL["muted"])


def exponent(ax, x, y, val, color, name="α", ci=None, fmt="{:.2f}"):
    """Print the fitted exponent on the line, just above its right end (stays inside the axes)."""
    s = f"{name} = {fmt.format(val)}" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "")
    return ax.annotate(s, (x, y), xytext=(0, 7), textcoords="offset points", ha="right", va="bottom", fontsize=8,
                       color=COL["ink"], bbox=dict(boxstyle="round,pad=0.15", fc=COL["surface"], ec=color, lw=0.8))


def deoverlap(ax, anns) -> None:
    """Push exponent boxes that land on top of each other upward (in points) so every label stays legible."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    top = -np.inf
    for a in sorted(anns, key=lambda a: a.get_window_extent(r).y0):
        bb = a.get_window_extent(r)
        if bb.y0 < top + 3:
            ox, oy = a.xyann
            a.xyann = (ox, oy + (top + 3 - bb.y0) * 72 / fig.dpi)
            bb = a.get_window_extent(r)
        top = bb.y1


def shade(hexcol: str, f: float) -> tuple:
    """Blend a series color toward the surface (f = 0 -> color, 1 -> white) for an ordinal ramp."""
    r, g, b = mcolors.to_rgb(hexcol)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def save(fig, out: Path, name: str, rows: list[dict]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"{name}.png"
    fig.savefig(png, dpi=200)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {png} (+ .pdf, .csv with {len(rows)} rows)")
    return png


def about(out: Path, key: str, name: str, message: str, data: str, regime: str) -> None:
    """One ABOUT line per figure in <out>/README.md (merged by figure key, other lines kept)."""
    readme = out / "README.md"
    head = "# outputs/diag/fig — the DIAG figure set\n\nOne line per figure: path · message · data source · regime. " \
           "Regenerate with `python experiments/figs/diag_fig.py <fig>` (every number comes from a file, none typed).\n\n"
    line = f"- **{key}** `{name}.png` (+ .pdf, .csv) — message: {message} — data: {data} — regime: {regime}"
    old = readme.read_text().splitlines() if readme.exists() else []
    kept = [l for l in old if l.strip() and not l.startswith("#") and not l.startswith(f"- **{key}**")
            and not l.startswith("One line per figure")]
    lines = sorted(kept + [line], key=lambda l: int(re.search(r"\*\*F(\d+)", l).group(1)) if re.search(r"\*\*F(\d+)", l) else 99)
    readme.write_text(head + "\n".join(lines) + "\n")


def rel(p: Path) -> str:
    """Repo-relative path for captions when inside the repo, else the absolute path."""
    return str(p.resolve().relative_to(REPO)) if REPO in p.resolve().parents else str(p)


def load_json(path: Path):
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def missing(fig: str, *paths: Path) -> bool:
    gone = [str(p) for p in paths if not p.exists()]
    if gone:
        print(f"{fig}: inputs missing — " + ", ".join(gone))
    return bool(gone)


def cond_norm(cond: str | None) -> str:
    """'tau1.5L12' -> 'tau1.5', ''/None -> 'base': the recorded D1 configs carry the D3 cond tags with a layer suffix."""
    return re.sub(r"L\d+$", "", (cond or "base").strip()) or "base"


def by_layer(cells: list[dict], layer: int | None) -> list[dict]:
    if layer is None or not any("layer" in c for c in cells):
        return cells
    sel = [c for c in cells if c.get("layer") in (None, layer)]
    return sel or cells


def pick(cells: list[dict], qtype: str, arm: str, locus: str | None = None, layer: int | None = None,
         cond: str = "base") -> dict | None:
    """The one fit cell for (qtype, arm, locus, layer) at the base condition; None if absent."""
    for c in cells:
        if c.get("qtype") == qtype and c.get("arm") == arm and cond_norm(c.get("cond")) == cond \
                and (locus is None or c.get("locus") == locus) and (layer is None or c.get("layer") in (None, layer)):
            return c
    return None


def n_range(ns) -> str:
    ns = [int(n) for n in ns]
    return f"N = {min(ns)}…{max(ns)}" if len(ns) > 1 else f"N = {ns[0]}"


# ----------------------------------------------------------------------------- F8 (drawable today)
# ----------------------------------------------------------------------------- F5 (drawable today)
# ----------------------------------------------------------------------------- F1 / F4 (alpha.json)
def default_qtype(items: list[dict], qtype: str | None) -> str | None:
    if qtype:
        return qtype
    qs = [c["qtype"] for c in items]
    return "char_at_frame" if "char_at_frame" in qs else (qs[0] if qs else None)


COUNT_FIXED = {"steps_in_room", "crowd_count"}   # count qtypes: F1 uses the fixed-count 0->1 stratum


def fig_f1(out: Path, fits: Path, layer=20, qtype=None, **_) -> bool:
    p = fits / "alpha.json"
    if missing("F1", p):
        return False
    cells = [c for c in load_json(p)["cells"] if qtype in (None, c["qtype"])]
    order = NIAH + DC
    qs = sorted({c["qtype"] for c in cells}, key=lambda q: order.index(q) if q in order else 99)
    picked = {(q, arm, locus): pick(cells, q, arm, locus, layer) for q in qs for arm, locus, _ in SERIES}
    if not any(picked.values()):
        print(f"F1: inputs missing — no base cells at layer {layer} in", p)
        return False
    fig, ax = plt.subplots(figsize=(max(5.6, 1.9 * len(qs) + 3.0), 4.6),
                           gridspec_kw=dict(left=0.10, right=0.98, top=0.80, bottom=0.17))
    w, rows, ranges, seen = 0.19, [], {}, set()
    for i, q in enumerate(qs):
        for j, (arm, locus, lab) in enumerate(SERIES):
            c = picked[(q, arm, locus)]
            if not c:
                continue
            fixed = False
            if q in COUNT_FIXED and locus == "final":
                # count types: the pooled slope mixes k (which grows with N) with N; use the fixed-count
                # 0 -> 1 flips when the fitter produced that stratum (by_gold["0"]: >=5 pairs per N, >=3 N)
                bg = (c.get("by_gold") or {}).get("0")
                if bg and bg.get("alpha") is not None and bg.get("ci"):
                    c = {**c, "alpha": bg["alpha"], "ci": bg["ci"], "N": bg.get("N", c["N"]), "r2": bg.get("r2"), "n": bg.get("n", c.get("n"))}
                    fixed = True
            x = i + (j - 1.5) * w
            lo, hi = c.get("ci") or (c["alpha"], c["alpha"])
            ax.bar(x, c["alpha"], width=w * 0.92, color=COL[arm], label=lab if lab not in seen else None, zorder=2)
            seen.add(lab)
            ax.errorbar(x, c["alpha"], yerr=[[c["alpha"] - lo], [hi - c["alpha"]]], fmt="none", ecolor=COL["ink"],
                        elinewidth=1, capsize=3, zorder=3)
            ax.text(x, max(hi, c["alpha"]) + 0.02, f"{c['alpha']:.2f}", ha="center", va="bottom", fontsize=7.8, color=COL["ink"])
            ranges.setdefault(n_range(c["N"]), []).append(f"{q}/{lab}")
            rows.append(dict(qtype=q, series=lab, arm=arm, locus=locus, cond=cond_norm(c.get("cond")), layer=c.get("layer"),
                             alpha=c["alpha"], ci_lo=lo, ci_hi=hi, r2=c.get("r2"), N_min=min(c["N"]), N_max=max(c["N"]),
                             n_N=len(c["N"]), n_rows_min=min(c.get("n") or [0]), fixed_count_0to1=fixed))
    ax.axhline(0, color=COL["muted"], lw=0.8)
    ax.set_xticks(range(len(qs)))
    ax.set_xticklabels([q + ("\n(fixed count 0→1)" if any(r["qtype"] == q and r["fixed_count_0to1"] for r in rows) else "") for q in qs])
    ax.set_ylabel("α  (single-frame influence ∝ N^−α)")
    ymax, ymin = max(r["ci_hi"] for r in rows), min(min(r["ci_lo"] for r in rows), 0.0)
    ax.set_ylim(ymin - 0.06, ymax * 1.35 + 0.05)          # headroom for the one legend row
    ax.legend(ncol=4, loc="upper center")
    claim(fig, "One frame's influence on the answer: the read dilutes, the fact does not, the gate flattens",
          f"exponent of the flip response vs N with 95% CI; layer {layer}; deployed read = images then question (the paper's layout)")
    nr = " / ".join(sorted(ranges)) if len(ranges) > 1 else next(iter(ranges))
    footer(fig, f"official test rows, frozen model; N ranges per cell: {nr} (count bars: fixed-count 0→1 stratum).  Source: {rel(p)} "
                "(D1); bars = power-law fit on medians, whiskers = bootstrap 95% CI; the frozen fenced answer row (at the floor) is not a bar.")
    save(fig, out, "F1_alpha_ladder", rows)
    about(out, "F1", "F1_alpha_ladder", "the deployed and question-first reads decay as N^−α (α ≈ 0.5–0.9); the fenced "
          "fact is flat; the gated read is flat for the needle types and still decays for steps_in_room",
          str(rel(p)), "official MMReD (DIAG D1/D1b), frozen model")
    return True


def fig_f4(out: Path, fits: Path, layer=20, qtype=None, **_) -> bool:
    p = fits / "alpha.json"
    if missing("F4", p):
        return False
    cells = load_json(p)["cells"]
    qtype = default_qtype(cells, qtype)
    lines = {(arm, locus): pick(cells, qtype, arm, locus, layer) for arm, locus, _ in SERIES}
    lines = {k: v for k, v in lines.items() if v}
    if not lines:
        print(f"F4: inputs missing — no base cells for {qtype} at layer {layer} in", p)
        return False
    dep = lines.get(("plain", "final")) or {}
    slot = lines.get(("fenced", "slot_t")) or {}
    fen_read = pick(cells, qtype, "fenced", "final", layer) or {}
    perm_src = slot if ((((slot.get("floors") or {}).get("perm") or {}).get("median")) or 0) > 0 else fen_read   # slot_t perm floor is often 0
    perm = ((perm_src.get("floors") or {}).get("perm") or {}).get("median")
    perm_max = ((perm_src.get("floors") or {}).get("perm") or {}).get("max")
    perm_locus = perm_src.get("locus")
    ctrl = ((dep.get("floors") or {}).get("ctrl") or {}).get("median")
    pos = dep.get("by_position") or {}                              # D6: α by flip position -> side panel (deployed arm)
    fig, axs = plt.subplots(1, 2 if pos else 1, figsize=(8.2 if pos else 6.4, 4.7), squeeze=False,
                            gridspec_kw=dict(left=0.09, right=0.985, top=0.80, bottom=0.20, wspace=0.28,
                                             width_ratios=[3.2, 1] if pos else [1]))
    ax = axs[0, 0]
    ns_all = sorted({int(n) for c in lines.values() for n in c["N"]})
    xlog2(ax, ns_all)
    ax.set_yscale("log")
    rows, anns, ys = [], [], []
    for arm, locus, lab in SERIES:
        c = lines.get((arm, locus))
        if not c:
            continue
        N, med = np.array(c["N"], float), np.array(c["median"], float)
        lo, hi = c.get("iqr_lo"), c.get("iqr_hi")
        if lo and hi:
            ax.fill_between(N, lo, hi, color=COL[arm], alpha=0.12, lw=0)
            ys += [v for v in lo + hi if v and v > 0]
        ys += [v for v in med if v > 0]
        ax.plot(N, med, marker=MARK[arm], color=COL[arm], label=lab)
        anns.append(exponent(ax, N[-1], med[-1], c["alpha"], COL[arm], ci=c.get("ci")))
        rows += [dict(qtype=qtype, series=lab, arm=arm, locus=locus, layer=c.get("layer"), N=int(n), median=m, iqr_lo=l, iqr_hi=h,
                      n=k, alpha=c["alpha"], ci_lo=(c.get("ci") or [None, None])[0], ci_hi=(c.get("ci") or [None, None])[1])
                 for n, m, l, h, k in zip(N, med, lo or [None] * len(N), hi or [None] * len(N), c.get("n") or [None] * len(N))]
    ymin = min(ys + ([perm] if perm else []))
    ymax = max(ys)
    ax.set_ylim(ymin / 1.8, ymax * 2.2)
    if perm and perm > 0:
        ax.axhspan(ax.get_ylim()[0], perm, color=COL["floor"], zorder=0, lw=0)
        ax.text(ax.get_xlim()[1] / 1.03, perm, "permutation floor (bf16 reorder)", ha="right", va="top", fontsize=7.5, color=COL["muted"])
        rows.append(dict(qtype=qtype, series=f"permutation floor (fenced arm, {perm_locus} locus)", N=None, median=perm, layer=perm_src.get("layer")))
    if ctrl and ctrl > 0:
        ax.axhline(ctrl, color=COL["muted"], ls=":", lw=1.3, zorder=1)
        ax.text(ax.get_xlim()[0] * 1.05, ctrl, "control edit elsewhere", ha="left", va="bottom", fontsize=7.5, color=COL["muted"])
        rows.append(dict(qtype=qtype, series="control floor (deployed arm)", N=None, median=ctrl, layer=dep.get("layer")))
    shade_train(ax)
    deoverlap(ax, anns)
    ax.set_ylabel("median ‖Δh‖ at the answer row (log)")
    handles, labels = ax.get_legend_handles_labels()
    if perm and perm > 0:
        handles.append(Patch(facecolor=COL["floor"], edgecolor="none")); labels.append("permutation floor (bf16 reorder)")
    if ctrl and ctrl > 0:
        handles.append(Line2D([], [], color=COL["muted"], ls=":", lw=1.3)); labels.append("control edit elsewhere")
    ax.legend(handles, labels, loc="lower left", fontsize=8)
    if pos:
        side = axs[0, 1]
        vals = [v.get("alpha", v) if isinstance(v, dict) else v for v in pos.values()]
        side.bar(range(len(pos)), vals, color=COL["plain"], width=0.6)
        for i, v in enumerate(vals):
            side.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
        side.set_xticks(range(len(pos)))
        side.set_xticklabels(list(pos), fontsize=7.5)
        side.set_ylim(0, max(vals) * 1.25 + 0.02)
        side.set_title("α by flip position\n(deployed read)", fontsize=8, loc="center")
        side.set_xlabel("flipped frame")
        rows += [dict(qtype=qtype, series="deployed read (by position)", arm="plain", position=k, alpha=v) for k, v in zip(pos, vals)]
    claim(fig, "One frame's influence on the answer: the deployed read dilutes with N, the fenced fact and the gated read do not",
          f"{qtype}, layer {layer}: medians over flip pairs with IQR bands; α [95% CI] printed per series")
    omit = (f"; the frozen fenced read (fenced arm, answer row) is omitted: α = {fen_read['alpha']:.2f}, median "
            f"{min(fen_read['median']):.2f}–{max(fen_read['median'][2:] or fen_read['median']):.2f} at N ≥ 32 vs permutation floor max "
            f"{perm_max:.2f}") if fen_read and perm_max else ""
    footer(fig, f"{OFFICIAL}, {n_range(ns_all)}.  Source: {rel(p)} (D1 flip influence; D6 by position); grey band = permutation "
                f"floor (fenced arm, median, measured at the {perm_locus} locus); dotted = answer-preserving control edit (deployed arm, median){omit}.")
    save(fig, out, "F4_influence_vs_N", rows)
    about(out, "F4", "F4_influence_vs_N", "the deployed read's flip response decays toward the floor with N while the fenced "
          "fact and the gated read stay flat; question-first decays faster",
          str(rel(p)), "official MMReD (DIAG D1/D6), frozen model")
    return True


# ----------------------------------------------------------------------------- F2 / F3 (sharelaw*.json)


# ----------------------------------------------------------------------------- F10 (margins.json)
def fig_f10(out: Path, fits: Path, qtype=None, **_) -> bool:
    p = fits / "margins.json"
    if missing("F10", p):
        return False
    cells = [c for c in load_json(p)["cells"] if cond_norm(c.get("cond")) == "base"]
    qs = [q for q in ("char_at_frame", "steps_in_room") if qtype in (None, q) and any(c["qtype"] == q for c in cells)]
    if not qs and cells:
        qs = [default_qtype(cells, qtype)]
    if not qs:
        print("F10: inputs missing — no base cells in", p)
        return False
    fig, axs = plt.subplots(1, len(qs), figsize=(4.9 * len(qs) + 0.6, 4.7), squeeze=False,
                            gridspec_kw=dict(left=0.09 if len(qs) == 1 else 0.065, right=0.985, top=0.80, bottom=0.17, wspace=0.24))
    rows, handles = [], {}
    for i, (ax, q) in enumerate(zip(axs[0], qs)):
        sub = {arm: next((c for c in cells if c["qtype"] == q and c["arm"] == arm), None) for arm in ("plain", "qfirst", "gated")}
        sub = {k: v for k, v in sub.items() if v}
        Ns = sorted({int(n) for c in sub.values() for n in c["N"]})
        xlog2(ax, Ns)
        floor = [max((c["noise_floor"][c["N"].index(n)] for c in sub.values() if n in c["N"] and c.get("noise_floor")), default=0.0) for n in Ns]
        if any(floor):
            ax.fill_between(Ns, [-f for f in floor], floor, color=COL["floor"], lw=0, zorder=0)
            handles.setdefault("bf16 noise floor (± per N)", Patch(facecolor=COL["floor"], edgecolor="none"))
        anns = []
        for arm in ("plain", "qfirst", "gated"):
            c = sub.get(arm)
            if not c:
                continue
            N, m = [int(n) for n in c["N"]], [float(v) for v in c["margin_median"]]
            lo, hi = c.get("iqr_lo") or c.get("margin_iqr_lo"), c.get("iqr_hi") or c.get("margin_iqr_hi")
            if lo and hi:
                ax.fill_between(N, lo, hi, color=COL[arm], alpha=0.12, lw=0)
            ax.plot(N, m, marker=MARK[arm], color=COL[arm], label=LABEL[arm])
            anns.append(exponent(ax, N[-1], m[-1], m[-1], COL[arm], name="m", fmt="{:+.2f}"))
            rows += [dict(qtype=q, series=LABEL[arm], arm=arm, N=n, margin_median=v, iqr_lo=l, iqr_hi=h, accuracy=a, flip_changes_answer=fl,
                          noise_floor=nf, n=k)
                     for n, v, l, h, a, fl, nf, k in zip(N, m, lo or [None] * len(N), hi or [None] * len(N), c.get("accuracy") or [None] * len(N),
                                                          c.get("flip_changes_answer") or [None] * len(N), c.get("noise_floor") or [None] * len(N),
                                                          c.get("n") or [None] * len(N))]
        ax.axhline(0, color=COL["ink"], lw=1)
        ax.text(ax.get_xlim()[1] / 1.03, 0, "decision boundary", ha="right", va="bottom", fontsize=7.5, color=COL["muted"])
        shade_train(ax)
        ns = next((c.get("n") for c in sub.values() if c.get("n")), None)
        if ns and len(set(ns)) > 1:
            ax.text(0.98, 0.02, "rows per N: " + " · ".join(str(int(k)) for k in ns), transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=7.2, color=COL["muted"])
        ax.set_ylabel("first-token logit margin, gold − best rival (median)")
        ax.set_title(f"{'ab'[i]}  {QLAB.get(q, q)}")
        deoverlap(ax, anns)
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    axs[0, 0].legend(list(handles.values()), list(handles.keys()), loc="lower left", fontsize=8)   # the needle panel's lower left is empty
    claim(fig, "The first-token margin slides through zero with N; the gate holds it for the needle, not for the count",
          "median gold − best-rival logit margin at the first answer token; bands = IQR over rows; grey = bf16 noise floor")
    footer(fig, f"{OFFICIAL}.  Source: {rel(p)} (D1 margins); accuracy, flip_changes_answer and rows-per-N for every point are in the csv; "
                "the frozen fenced read is not drawn.")
    save(fig, out, "F10_margin_vs_N", rows)
    about(out, "F10", "F10_margin_vs_N", "the deployed and question-first margins slide through zero with N; the gated margin holds for "
          "the needle and collapses for steps_in_room", str(rel(p)), "official MMReD (DIAG D1), frozen model")
    return True


# ----------------------------------------------------------------------------- CLI
FIGS = {"f1": fig_f1, "f4": fig_f4, "f10": fig_f10}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fig", choices=list(FIGS) + ["all-available"])
    ap.add_argument("--fits", type=Path, default=FITS_DEFAULT, help="dir with alpha.json and margins.json")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--layer", type=int, default=20, help="layer to draw for the JSON-driven figures")
    ap.add_argument("--qtype", default=None, help="restrict the JSON-driven figures to one question type")
    a = ap.parse_args(argv)
    style()
    todo = list(FIGS) if a.fig == "all-available" else [a.fig]
    done, failed = {}, []
    for f in todo:
        try:
            done[f] = FIGS[f](out=a.out, fits=a.fits, layer=a.layer, qtype=a.qtype)
        except Exception as e:                       # one figure's failure never aborts the set
            if a.fig != "all-available":
                raise
            tb = e.__traceback__
            while tb is not None and tb.tb_next is not None:
                tb = tb.tb_next
            where = f" ({Path(tb.tb_frame.f_code.co_filename).name}:{tb.tb_lineno})" if tb else ""
            print(f"{f.upper()}: failed — {type(e).__name__}: {e}{where}")
            done[f] = False
            failed.append(f)
            plt.close("all")
    print("drawn:", [f for f, ok in done.items() if ok] or "none", "| skipped:", [f for f, ok in done.items() if not ok and f not in failed] or "none",
          "| failed:", failed or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
