#!/usr/bin/env python3
"""Build the peer-facing status page (static HTML + inline SVG) from the per-task numbers.

Sources (all Qwen2.5-VL-7B frozen 4-bit unless stated):
  VNBench  s1u_unit/TABLE.md (T, E frame lo), s1_eval planted_N64/plain, s4_method twopass_{oracle,fold*}, CURVES.md, TWOPASS.md,
           TWOPASS_UNIFORM.md, s5_photo/SHARE_LAW.md, docs/GATE_DESIGN_2026-10-14.md (read geometry), outputs/diag/INDEX.md (flip ladder)
  MMReD    s1u_unit/TABLE_seq8.md (T, E, F(N8) = plain at N=8, E by k), outputs/diag/fits (gate AUC)
  HERBench s1u_unit/TABLE.md (T, E frame hi), s1_eval planted_N64/plain, s4_method twopass_{oracle,union}, s2_fit AUC
  MINERVA  s1u_unit/TABLE.md (T, E frame hi), s1_eval planted_N64/plain, s4_method twopass_{oracle,union}, s2_fit AUC
Compiled in docs/gate_design_2026-10-14/oracle_vs_gate_tables.md (2026-10-16).
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
OUT_DEFAULT = REPO / "docs" / "four_walls_2026-10-20.html"

# ----------------------------------------------------------------------------------------------------------------
# Classification rule (pre-registered thresholds)
TEXT_T = 0.60        # T >= this: the text alone answers; dropped from every claim
PERC_GAP = 0.20      # E - T < this: perception / reasoning wall
NWALL_GAP = 0.10     # E - P >= this: N-wall
GATE_GAP = 0.10      # O - G >= this: gate wall
KLIM_E = 0.70        # E on rows with k >= 5 below this: k-limited


@dataclass(frozen=True)
class Task:
    name: str
    k: str                       # evidence frames per question (typical)
    T: float                     # text only
    E: float                     # evidence-only read (unfenced, the labelled frames)
    P: float                     # plain dense read at the reference N
    O: Optional[float] = None    # two-pass oracle (labels as the gate, packed re-read)
    G: Optional[float] = None    # two-pass behind our probe gate
    Ek5: Optional[float] = None  # E on rows with >= 5 evidence frames
    whole: bool = False          # evidence is the whole video (k = N)
    auc: Optional[float] = None  # per-frame probe AUC at L20 (held out)
    note: str = ""


def gap(a: float, b: float) -> float:
    """Accuracies are 3-decimal table values; round the difference so 0.993 - 0.893 compares as 0.100."""
    return round(a - b, 3)


def classify(t: Task) -> str:
    if t.T >= TEXT_T:
        return "text"
    if t.whole:
        return "kwall"
    if gap(t.E, t.T) < PERC_GAP:
        return "perception"
    if gap(t.E, t.P) >= NWALL_GAP:
        return "nwall"
    return "nowall"


def flags(t: Task) -> List[str]:
    out = []
    if not t.whole and t.Ek5 is not None and t.Ek5 < KLIM_E:
        out.append("k-limited")
    if t.O is not None and t.G is not None and gap(t.O, t.G) >= GATE_GAP:
        out.append("gate wall")
    return out


# ----------------------------------------------------------------------------------------------------------------
# Per-task numbers
VNBENCH = [  # planted N=64, 150 rows per task (cnt_edit1 144); E = frame@lo; G = fold gates
    Task("ret_edit1", "1", 0.260, 1.000, 1.000, 1.000, 1.000, auc=1.000),
    Task("ret_insert1", "1", 0.200, 0.987, 0.993, 0.987, 0.987, auc=1.000),
    Task("ret_insert2", "1", 0.240, 0.947, 0.887, 0.947, 0.907, auc=0.981),
    Task("ord_edit1", "4", 0.233, 0.993, 0.893, 0.987, 0.993, auc=1.000),
    Task("ord_insert1", "4", 0.180, 0.987, 0.800, 0.987, 0.987, auc=1.000),
    Task("ord_insert2", "4", 0.280, 0.993, 0.613, 0.993, 0.967, auc=1.000),
    Task("cnt_edit1", "1–6", 0.293, 1.000, 0.632, 0.986, 0.965, Ek5=1.000, auc=1.000),
    Task("cnt_insert1", "1–6", 0.240, 0.807, 0.387, 0.807, 0.793, Ek5=0.636, auc=1.000),
    Task("cnt_edit2", "4", 0.327, 0.207, 0.247, 0.207, 0.200, auc=1.000, note="32B reads the same evidence at 0.34"),
]
MMRED = [  # official seq_len_8 test, 50 rows per type; P = plain read of the 8 frames (unit-table run);
    # O / G = the two-pass ladder at seq 8 (jobs 231593 oracle, 231609 behind the L20 probe fitted on the seq16 train
    # capture), both scored on the rows with a non-empty evidence set, as E (steps_in_room 19, last_at_room 40,
    # first_at_room 44, crowd_count 39 rows; 50 elsewhere). O equals E exactly: same frames, same read.
    Task("char_at_frame", "1", 0.000, 1.000, 0.860, O=1.000, G=0.980, auc=1.00),
    Task("char_on_char_at_frame", "1", 0.000, 0.480, 0.440, O=0.480, G=0.480, auc=1.00, note="one-frame perception: InternVL 0.92"),
    Task("char_on_char_final_app", "1–5+", 0.160, 0.760, 0.680, O=0.760, G=0.600, Ek5=0.467, auc=0.98),
    Task("char_on_char_first_app", "1–5+", 0.120, 0.840, 0.780, O=0.840, G=0.680, Ek5=0.688, auc=0.94),
    Task("crowd_count", "1–4", 0.180, 0.000, 0.240, O=0.000, G=0.026, auc=0.99,
         note="E, O, G on the 39 rows with a crowd, where every backbone answers 0; P on all 50: 0.91 on the 11 rows whose answer "
              "is 0, 0.05 on the 39 (the counting k-wall; gold = labelled frames on all 39)"),
    Task("crowded_room", "1–5+", 0.000, 0.940, 0.580, O=0.940, G=0.900, Ek5=1.000, auc=0.98),
    Task("final_app", "1", 0.000, 1.000, 0.720, O=1.000, G=0.000, auc=0.98,
         note="“the final step” is not a property of one frame: the probe learned the Step 16 caption of its training length "
              "and keeps nothing at seq 8 (Step 16 in 26/50 rows at seq 16, Steps 16–21 at seq 32)"),
    Task("first_app", "1", 0.000, 1.000, 0.780, O=1.000, G=0.880, auc=1.00, note="Step 1 missed in 6 rows"),
    Task("first_at_room", "2–5+", 0.080, 0.886, 0.800, O=0.886, G=0.886, Ek5=0.880, auc=0.99,
         note="E, O, G on the 44 rows with evidence (P 0.77 there); the 6 dropped rows answer Nobody (P 1.00)"),
    Task("last_at_room", "1–5+", 0.200, 0.675, 0.520, O=0.675, G=0.675, Ek5=0.353, auc=1.00,
         note="E, O, G on the 40 rows with evidence (P 0.50 there); the 10 dropped rows answer Nobody (P 0.50)"),
    Task("n_char_at_frame", "1", 0.300, 0.740, 0.500, O=0.740, G=0.740, auc=1.00),
    Task("n_empty", "1", 0.260, 0.560, 0.160, O=0.560, G=0.560, auc=1.00),
    Task("n_room_on_char_final_app", "1–5+", 0.360, 0.740, 0.480, O=0.740, G=0.680, Ek5=0.562, auc=0.99),
    Task("n_room_on_char_first_app", "1–5+", 0.400, 0.820, 0.640, O=0.820, G=0.680, Ek5=0.714, auc=0.98),
    Task("room_at_frame", "1", 0.500, 1.000, 0.720, O=1.000, G=1.000, auc=1.00),
    Task("room_empty", "all", 0.000, 0.280, 0.240, O=0.280, G=0.280, whole=True),
    Task("room_on_char_final_app", "1–5+", 0.580, 0.640, 0.540, O=0.640, G=0.680, Ek5=0.294, auc=0.99),
    Task("room_on_char_first_app", "1–5+", 0.560, 0.860, 0.680, O=0.860, G=0.760, Ek5=0.750, auc=0.98),
    Task("rooms_visited", "all", 0.480, 0.300, 0.320, O=0.300, G=0.300, whole=True, note="T > E: the text prior beats the frames"),
    Task("spend_alone", "all", 0.000, 0.080, 0.080, O=0.080, G=0.080, whole=True),
    Task("spend_together", "all", 0.000, 0.300, 0.280, O=0.300, G=0.300, whole=True),
    Task("steps_in_room", "1–5+", 0.360, 0.316, 0.580, O=0.316, G=0.263, Ek5=0.143, auc=1.00,
         note="E, O, G on the 19 rows with count ≥ 1; P on all 50: 0.74 on the 31 rows whose answer is 0, 0.26 on the 19. "
              "Both readings answer 1 on the counting rows (the counting k-wall); the labels check out (gold = labelled frames on all 19)"),
    Task("where_spend", "all", 0.000, 0.360, 0.360, O=0.360, G=0.360, whole=True),
    Task("who_spend", "2–5+", 0.000, 0.480, 0.380, O=0.480, G=0.500, Ek5=0.381, auc=1.00),
]
HERBENCH = [  # planted N=64 at 1 MP, 50 rows per task (AGAR 32); E = frame@hi; G = union gate
    Task("TSO", "~3", 0.140, 0.740, 0.380, 0.740, 0.620, auc=0.925),
    Task("AC", "~3", 0.040, 0.680, 0.300, 0.700, 0.060, auc=0.742, note="deployed recall 0.01"),
    Task("FAM", "~3", 0.440, 0.780, 0.640, 0.760, 0.500, auc=0.718),
    Task("FOM", "~3", 0.300, 0.740, 0.700, 0.720, 0.480, auc=0.737),
    Task("ASII", "~3", 0.680, 0.840, 0.760, 0.840, 0.760, auc=0.739),
    Task("AGAR", "~3", 0.719, 0.719, 0.938, 0.719, 0.750, auc=0.606),
    Task("AGBI", "~3", 0.840, 0.960, 0.940, 0.960, 0.900, auc=0.692),
    Task("AGLT", "~3", 0.820, 0.820, 0.840, 0.820, 0.820, auc=0.610),
    Task("SVA", "~3", 0.300, 0.300, 0.300, 0.300, 0.320, auc=0.886, note="ranking works (AUC 0.89), the read cannot use it"),
    Task("MEGL", "~3", 0.160, 0.180, 0.200, 0.180, 0.200, auc=0.541),
    Task("MPDR", "~3", 0.280, 0.240, 0.280, 0.220, 0.320, auc=0.563),
]
MINERVA = [  # planted N=64 at 1 MP; E = frame@hi; G = union gate (no MINERVA labels in the fit)
    Task("reading", "~3", 0.180, 0.620, 0.440, 0.620, 0.420, auc=0.673),
    Task("object_recognition", "~3", 0.160, 0.460, 0.340, 0.460, 0.260, auc=0.666),
    Task("counting", "~3", 0.200, 0.320, 0.200, 0.320, 0.220, auc=0.622),
    Task("numerical_reasoning", "~3", 0.280, 0.340, 0.300, 0.340, 0.340, auc=0.643),
    Task("event_occurrence", "~3", 0.120, 0.300, 0.280, 0.300, 0.260, auc=0.639),
    Task("spatial_perception", "~3", 0.120, 0.280, 0.220, 0.280, 0.220, auc=0.665),
    Task("temporal_reasoning", "~3", 0.180, 0.280, 0.360, 0.280, 0.260, auc=0.588),
    Task("cause_and_effect", "~3", 0.245, 0.347, 0.367, 0.347, 0.306, auc=0.584, note="49 rows"),
    Task("counterfactual", "~3", 0.226, 0.194, 0.129, 0.194, 0.129, auc=0.681, note="31 rows"),
    Task("situational_awareness", "~3", 0.200, 0.500, 0.600, 0.500, 0.267, auc=0.696, note="30 rows"),
    Task("state_changes", "~3", 0.067, 0.333, 0.400, 0.400, 0.400, auc=0.660, note="15 rows"),
    Task("goal_reasoning", "~3", 0.214, 0.286, 0.286, 0.286, 0.143, auc=0.571, note="14 rows"),
]

DATASETS = [
    ("VNBench", "real footage, 1 s planted needles, 9 tasks, planted N = 64", VNBENCH, 64),
    ("MMReD", "rendered rooms, 24 question types, official seq_len 8 test", MMRED, 8),
    ("HERBench", "egocentric footage, 11 tasks, planted N = 64 at 1 MP", HERBENCH, 64),
    ("MINERVA", "long real videos, 12 skills, planted N = 64 at 1 MP", MINERVA, 64),
]

TWO_PASS_CAP = {  # dataset -> sentence after "Reference N = …" above its table in section 5
    "MMReD": " O and G: the two-pass ladder at seq 8 (jobs 231593 oracle, 231609 behind the L20 probe fitted on the seq16 "
             "train capture). E, O and G count only the rows with at least one labelled evidence frame, so four types are "
             "scored on fewer than 50 rows (steps_in_room 19, crowd_count 39, last_at_room 40, first_at_room 44; the dropped "
             "rows answer 0 or Nobody) while P counts all 50; the notes give P on the same rows. The same ladder "
             "runs to seq 128: overall P 0.52 → 0.22, O 0.63 → 0.44, G 0.56 → 0.37; the seven one-frame types hold at E at "
             "every N, the twelve types whose evidence set grows with N fall with k, the five whole-video types equal P, and "
             "on every row where the probe kept exactly the labelled frames the answer equals the oracle's "
             "(<code>outputs/scaleup/mmred/qwen2.5-vl-7b/s4_method/LADDER.md</code>).",
}

# Groups for the pooled table (unweighted mean of task accuracies)
GROUPS = [  # dataset, table title, members (None = resolved by class), short title for the figure
    ("VNBench", "retrieval (ret_*)", ["ret_edit1", "ret_insert1", "ret_insert2"], "retrieval"),
    ("VNBench", "ordering (ord_*)", ["ord_edit1", "ord_insert1", "ord_insert2"], "ordering"),
    ("VNBench", "counting, one kind (cnt_edit1, cnt_insert1)", ["cnt_edit1", "cnt_insert1"], "counting, one kind"),
    ("VNBench", "counting, two kinds (cnt_edit2)", ["cnt_edit2"], "counting, two kinds"),
    ("MMReD", "12 N-wall types (index, appearance, counts in one frame)", None, "12 N-wall types"),
    ("MMReD", "4 types already read at N = 8", None, "4 types read at N = 8"),
    ("MMReD", "3 perception / format types", None, "3 perception / format types"),
    ("MMReD", "5 whole-video types (k = N)", None, "5 whole-video types"),
    ("HERBench", "TSO, AC, FAM", ["TSO", "AC", "FAM"], "TSO, AC, FAM"),
    ("HERBench", "FOM", ["FOM"], "FOM"),
    ("HERBench", "AGAR, AGBI, AGLT, ASII", ["AGAR", "AGBI", "AGLT", "ASII"], "AGAR, AGBI, AGLT, ASII"),
    ("HERBench", "SVA, MEGL, MPDR", ["SVA", "MEGL", "MPDR"], "SVA, MEGL, MPDR"),
    ("MINERVA", "reading, object recognition", ["reading", "object_recognition"], "reading, objects"),
    ("MINERVA", "situational awareness, state changes", ["situational_awareness", "state_changes"], "situational, state changes"),
    ("MINERVA", "the other 8 skills", None, "other 8 skills"),
]

CLASS_LABEL = {
    "nwall": "N-wall",
    "perception": "perception / reasoning wall",
    "kwall": "k-wall",
    "nowall": "no wall at this N",
    "text": "text-answerable",
}
CLASS_SHORT = {"nwall": "N-wall", "perception": "perception", "kwall": "k-wall", "nowall": "no wall", "text": "text", "mixed": "mixed"}
CLASS_LABEL["mixed"] = "mixed"


def tasks_of(dataset: str) -> List[Task]:
    return next(t for n, _, t, _ in DATASETS if n == dataset)


def resolve_group(dataset: str, members: Optional[List[str]], title: str) -> List[Task]:
    tasks = tasks_of(dataset)
    if members is not None:
        return [t for t in tasks if t.name in members]
    by_class = {}
    for t in tasks:
        by_class.setdefault(classify(t), []).append(t)
    if dataset == "MMReD":
        key = {"12 N": "nwall", "4 types": "nowall", "3 perc": "perception", "5 whole": "kwall"}
        for prefix, cls in key.items():
            if title.startswith(prefix):
                return by_class[cls]
    if dataset == "MINERVA":
        return by_class["perception"]
    raise ValueError(title)


def mean(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def f2(v: Optional[float]) -> str:
    return "–" if v is None else f"{v:.2f}"


def chip(cls: str, text: Optional[str] = None) -> str:
    return f'<span class="chip chip-{cls}">{text or CLASS_SHORT[cls]}</span>'


# ----------------------------------------------------------------------------------------------------------------
# SVG helpers (static, theme-aware through CSS classes)

def _ticks_fmt(v: float) -> str:
    return f"{v:g}"


def line_chart(series: List[dict], xs: List[float], *, title: str, ylabel: str, xlabel: str = "N (frames)",
               ylim=(0.0, 1.0), yticks=None, ylog=False, width=480, height=270, note: str = "") -> str:
    """series: [{name, values (None allowed), cls, dash}] ; xs on a log2 axis."""
    left, right, top, bottom = 46, 14, 30, 44
    plot_h = height - top - bottom
    legend_y0 = top + plot_h + 44          # legend sits under the x-axis label, never over the lines
    height = legend_y0 + 15 * len(series) + 4
    w, h = width - left - right, plot_h
    lx = [math.log2(x) for x in xs]
    x0, x1 = min(lx), max(lx)

    def X(x: float) -> float:
        return left + (math.log2(x) - x0) / (x1 - x0) * w

    def Y(y: float) -> float:
        if ylog:
            a, b = math.log10(ylim[0]), math.log10(ylim[1])
            return top + h - (math.log10(y) - a) / (b - a) * h
        return top + h - (y - ylim[0]) / (ylim[1] - ylim[0]) * h

    yticks = yticks or ([0, 0.2, 0.4, 0.6, 0.8, 1.0] if not ylog else [2, 5, 10, 20, 40])
    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{title}">']
    parts.append(f'<text class="ct" x="{left}" y="16">{title}</text>')
    for yt in yticks:
        y = Y(yt)
        parts.append(f'<line class="grid" x1="{left}" x2="{left + w}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tk" x="{left - 6}" y="{y + 4:.1f}" text-anchor="end">{_ticks_fmt(yt)}</text>')
    for x in xs:
        parts.append(f'<text class="tk" x="{X(x):.1f}" y="{top + h + 16}" text-anchor="middle">{x:g}</text>')
    parts.append(f'<line class="axis" x1="{left}" x2="{left + w}" y1="{top + h}" y2="{top + h}"/>')
    parts.append(f'<text class="tk" x="{left + w / 2:.1f}" y="{top + h + 32}" text-anchor="middle">{xlabel}</text>')
    parts.append(f'<text class="tk" transform="translate(12 {top + h / 2:.1f}) rotate(-90)" text-anchor="middle">{ylabel}</text>')
    for s in series:
        pts = [(X(x), Y(v)) for x, v in zip(xs, s["values"]) if v is not None]
        d = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f} {py:.1f}" for i, (px, py) in enumerate(pts))
        dash = ' stroke-dasharray="6 4"' if s.get("dash") else ""
        parts.append(f'<path class="ln {s["cls"]}" d="{d}"{dash}/>')
        for px, py in pts:
            parts.append(f'<circle class="pt {s["cls"]}" cx="{px:.1f}" cy="{py:.1f}" r="3.2"/>')
    # legend
    lx_, ly_ = left + 8, legend_y0
    for i, s in enumerate(series):
        y = ly_ + i * 15
        dash = ' stroke-dasharray="6 4"' if s.get("dash") else ""
        parts.append(f'<line class="ln {s["cls"]}" x1="{lx_}" x2="{lx_ + 22}" y1="{y}" y2="{y}"{dash}/>')
        parts.append(f'<text class="lg" x="{lx_ + 28}" y="{y + 4}">{s["name"]}</text>')
    if note:
        parts.append(f'<text class="tk" x="{left + w}" y="{top + h - 6}" text-anchor="end">{note}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def hbar_chart(rows: List[dict], *, title: str, width=480, note: str = "") -> str:
    """rows: [{name, a, b, cls}] two values per row (ALL, counting)."""
    left, right, top, rowh, gap = 190, 16, 34, 30, 8
    height = top + len(rows) * (rowh + gap) + 34
    w = width - left - right
    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{title}">',
             f'<text class="ct" x="12" y="16">{title}</text>']
    for xt in [0, 0.25, 0.5, 0.75, 1.0]:
        x = left + xt * w
        parts.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 4}" y2="{height - 26}"/>')
        parts.append(f'<text class="tk" x="{x:.1f}" y="{height - 10}" text-anchor="middle">{xt:g}</text>')
    for i, r in enumerate(rows):
        y = top + i * (rowh + gap)
        parts.append(f'<text class="lg" x="{left - 8}" y="{y + 10}" text-anchor="end">{r["name"]}</text>')
        parts.append(f'<rect class="bar {r["cls"]}" x="{left}" y="{y}" width="{r["a"] * w:.1f}" height="12"/>')
        parts.append(f'<text class="tk" x="{left + r["a"] * w + 4:.1f}" y="{y + 10}">{r["a"]:.2f}</text>')
        parts.append(f'<rect class="bar bar-light {r["cls"]}" x="{left}" y="{y + 14}" width="{r["b"] * w:.1f}" height="12"/>')
        parts.append(f'<text class="tk" x="{left + r["b"] * w + 4:.1f}" y="{y + 24}">{r["b"]:.2f}</text>')
    parts.append(f'<text class="tk" x="{left}" y="{top - 10}">dark: all tasks · light: inserted-image counting (cnt_insert1)</text>')
    if note:
        parts.append(f'<text class="tk" x="{width - right}" y="{height - 10}" text-anchor="end">{note}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def dumbbell(groups: List[dict], *, width=960) -> str:
    """One track per group with markers T, P, E, O, G on a 0-1 axis."""
    left, right, top, rowh = 330, 120, 40, 28
    height = top + len(groups) * rowh + 30
    w = width - left - right
    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="Five readings per task group">']
    for xt in [0, 0.25, 0.5, 0.75, 1.0]:
        x = left + xt * w
        parts.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 8}" y2="{height - 26}"/>')
        parts.append(f'<text class="tk" x="{x:.1f}" y="{height - 10}" text-anchor="middle">{xt:g}</text>')
    # legend
    legend = [("T text only", "mk-T"), ("P plain dense read", "mk-P"), ("E evidence-only", "mk-E"),
              ("O oracle two-pass", "mk-O"), ("G our gate two-pass", "mk-G")]
    lx = left
    for name, cls in legend:
        parts.append(marker(cls, lx, 18))
        parts.append(f'<text class="lg" x="{lx + 10}" y="{22}">{name}</text>')
        lx += 20 + 7 * len(name) + 10
    last_ds = None
    for i, g in enumerate(groups):
        y = top + i * rowh + 10
        if g["dataset"] != last_ds:
            parts.append(f'<text class="ds" x="8" y="{y + 4}">{g["dataset"]}</text>')
            last_ds = g["dataset"]
        parts.append(f'<text class="lg" x="{left - 10}" y="{y + 4}" text-anchor="end">{g["short"]}</text>')
        parts.append(f'<line class="track" x1="{left}" x2="{left + w}" y1="{y}" y2="{y}"/>')
        vals = {k: g[k] for k in "TPEOG" if g.get(k) is not None}
        if "E" in vals and "P" in vals:
            parts.append(f'<line class="span" x1="{left + vals["P"] * w:.1f}" x2="{left + vals["E"] * w:.1f}" y1="{y}" y2="{y}"/>')
        for k in "TPOGE":
            if k in vals:
                parts.append(marker(f"mk-{k}", left + vals[k] * w, y))
        parts.append(f'<foreignObject x="{left + w + 8}" y="{y - 10}" width="{right - 10}" height="20">'
                     f'<div xmlns="http://www.w3.org/1999/xhtml" class="chipwrap">{chip(g["cls"])}</div></foreignObject>')
    parts.append("</svg>")
    return "\n".join(parts)


def marker(cls: str, x: float, y: float) -> str:
    if cls == "mk-T":
        return f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="4.5"/>'
    if cls == "mk-P":
        return f'<rect class="{cls}" x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9"/>'
    if cls == "mk-E":
        return f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="5"/>'
    if cls == "mk-O":
        return f'<path class="{cls}" d="M{x:.1f} {y - 6:.1f} L{x + 6:.1f} {y:.1f} L{x:.1f} {y + 6:.1f} L{x - 6:.1f} {y:.1f} Z"/>'
    return f'<path class="{cls}" d="M{x:.1f} {y - 6:.1f} L{x + 6:.1f} {y + 5:.1f} L{x - 6:.1f} {y + 5:.1f} Z"/>'


# ----------------------------------------------------------------------------------------------------------------
# Tables

def task_table(dataset: str, tasks: List[Task], has_two_pass: bool) -> str:
    head = ["task", "k", "T", "E", "P", "O", "G", "E−T", "E−P", "O−G", "probe AUC", "wall", "flags / note"]
    if not has_two_pass:
        head = [h for h in head if h not in ("O", "G", "O−G")]
    rows = []
    for t in tasks:
        cls = classify(t)
        fl = ", ".join(flags(t))
        note = " · ".join(x for x in [fl, t.note] if x)
        cells = [f"<td class='tn'>{t.name}</td>", f"<td>{t.k}</td>", f"<td>{f2(t.T)}</td>", f"<td>{f2(t.E)}</td>",
                 f"<td>{f2(t.P)}</td>"]
        if has_two_pass:
            cells += [f"<td>{f2(t.O)}</td>", f"<td>{f2(t.G)}</td>"]
        cells += [f"<td class='{'pos' if gap(t.E, t.T) >= PERC_GAP else 'neg'}'>{gap(t.E, t.T):+.2f}</td>",
                  f"<td class='{'pos' if gap(t.E, t.P) >= NWALL_GAP else 'neg'}'>{gap(t.E, t.P):+.2f}</td>"]
        if has_two_pass:
            og = gap(t.O, t.G) if (t.O is not None and t.G is not None) else None
            cells.append(f"<td class='{'bad' if og is not None and og >= GATE_GAP else ''}'>{'–' if og is None else f'{og:+.2f}'}</td>")
        cells += [f"<td>{'–' if t.auc is None else f'{t.auc:.2f}'}</td>", f"<td>{chip(cls)}</td>", f"<td class='note'>{note}</td>"]
        rows.append(f"<tr class='r-{cls}'>{''.join(cells)}</tr>")
    thead = "".join(f"<th>{h}</th>" for h in head)
    return f"<div class='tw'><table class='data'><thead><tr>{thead}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"


def group_rows() -> List[dict]:
    out = []
    for dataset, title, members, short in GROUPS:
        ts = resolve_group(dataset, members, title)
        classes = {classify(t) for t in ts}
        cls = classes.pop() if len(classes) == 1 else "mixed"
        fl = sorted({f for t in ts for f in flags(t)})
        out.append(dict(dataset=dataset, title=title, short=short, n=len(ts), k=", ".join(sorted({t.k for t in ts})),
                        T=mean([t.T for t in ts]), E=mean([t.E for t in ts]), P=mean([t.P for t in ts]),
                        O=mean([t.O for t in ts]), G=mean([t.G for t in ts]), cls=cls, flags=fl, tasks=ts))
    return out


def group_table(groups: List[dict]) -> str:
    rows = []
    for g in groups:
        verdict = CLASS_LABEL[g["cls"]]
        if "gate wall" in g["flags"] and g["cls"] in ("nwall", "nowall"):
            verdict += ", then a gate wall"
        if "k-limited" in g["flags"]:
            verdict += " (k-limited rows)"
        rows.append(
            f"<tr class='r-{g['cls']}'><td class='tn'>{g['dataset']}</td><td>{g['title']}</td><td>{g['n']}</td>"
            f"<td>{f2(g['T'])}</td><td>{f2(g['E'])}</td><td>{f2(g['P'])}</td><td>{f2(g['O'])}</td><td>{f2(g['G'])}</td>"
            f"<td>{chip(g['cls'])} <span class='verdict'>{verdict}</span></td></tr>")
    return ("<div class='tw'><table class='data'><thead><tr><th>dataset</th><th>group</th><th>tasks</th><th>T</th><th>E</th>"
            "<th>P</th><th>O</th><th>G</th><th>wall by the rule</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


# ----------------------------------------------------------------------------------------------------------------
# Figures

N5 = [8, 16, 32, 64, 128]
FIG_LADDER_ALL = line_chart([
    dict(name="evidence-only read (no fillers)", values=[0.88] * 5, cls="c-E", dash=True),
    dict(name="two-pass, oracle gate", values=[0.885, 0.877, 0.878, 0.877, 0.891], cls="c-O"),
    dict(name="two-pass, our gate", values=[0.881, 0.873, 0.871, 0.866, 0.880], cls="c-G"),
    dict(name="plain dense read", values=[0.837, 0.795, 0.755, 0.717, 0.688], cls="c-P"),
    dict(name="same gate inside the fence (one forward)", values=[None, 0.48, 0.48, 0.48, 0.51], cls="c-F"),
], N5, title="VNBench planted, all 9 tasks (1,350 rows per N)", ylabel="accuracy", ylim=(0.0, 1.0))

FIG_LADDER_K56 = line_chart([
    dict(name="two-pass, oracle gate", values=[None, 0.78, 0.79, 0.78, 0.81], cls="c-O"),
    dict(name="two-pass, our gate", values=[None, 0.78, 0.78, 0.76, 0.79], cls="c-G"),
    dict(name="plain dense read", values=[None, 0.46, 0.35, 0.29, 0.27], cls="c-P"),
    dict(name="same gate inside the fence", values=[None, 0.01, 0.01, 0.01, 0.00], cls="c-F"),
], N5, title="Rows with 5–6 needles (104 rows per N)", ylabel="accuracy", ylim=(0.0, 1.0))

FIG_UNIFORM = line_chart([
    dict(name="two-pass, our gate (official sampling)", values=[0.51, 0.74, 0.82, 0.84], cls="c-G"),
    dict(name="plain dense read (official sampling)", values=[0.49, 0.67, 0.68, 0.65], cls="c-P"),
], [16, 64, 128, 256], title="VNBench, the benchmark's own uniform sampling", ylabel="accuracy (try 0)",
    ylim=(0.0, 1.0), note="N = 256 sees every needle: the dense read turns down")

FIG_FLIP = line_chart([
    dict(name="oracle-gated fence, slope 0.02", values=[27.9, 28.0, 27.0, 28.8, 26.6], cls="c-G"),
    dict(name="plain, slope 0.43–0.47", values=[19.6, 14.1, 10.8, 7.6, 5.3], cls="c-P"),
    dict(name="question-first, slope 0.77", values=[14.3, 10.7, 5.0, 2.5, 2.0], cls="c-Q"),
], N5, title="Single-frame influence on the answer row, L20 (MMReD needle)", ylabel="‖Δh‖ after flipping the needle frame",
    ylim=(1.5, 40), ylog=True, yticks=[2, 5, 10, 20, 40])

FIG_SHARE = line_chart([
    dict(name="gated fence (fillers carry 0)", values=[1.0] * 5, cls="c-G", dash=True),
    dict(name="measured, plain dense read", values=[0.501, 0.299, 0.183, 0.109, 0.058], cls="c-P"),
    dict(name="law k·eˢ/(k·eˢ+N−k), eˢ = 1.94", values=[0.482, 0.293, 0.162, 0.084, 0.042], cls="c-E", dash=True),
], N5, title="Needle share of the answer row's frame attention, L20 (VNBench)", ylabel="share of frame mass", ylim=(0.0, 1.0))

FIG_GEOM = hbar_chart([
    dict(name="packed re-read (the method)", a=0.880, b=0.83, cls="c-G"),
    dict(name="packed, question at its far distance", a=0.858, b=0.73, cls="c-O"),
    dict(name="kept frames at original positions", a=0.819, b=0.53, cls="c-Q"),
    dict(name="plain dense read of all 128", a=0.688, b=0.39, cls="c-P"),
    dict(name="kept frames fenced (no cross-frame attention)", a=0.507, b=0.28, cls="c-F"),
], title="Read geometry at N = 128, same fitted gate, same kept frames")


# ----------------------------------------------------------------------------------------------------------------
# Page

CSS = """
<style>
/* layout: one reading column (68ch) for prose; tables and figures break out to 1080px */
:root{
  --bg:#f3f5f7; --surface:#ffffff; --fg:#17202a; --muted:#5d6a77; --line:#d6dce3; --soft:#e9edf1;
  --accent:#0d6b76; --accent-ink:#ffffff;
  --w-nwall:#0d6b76; --w-perception:#6b7683; --w-kwall:#b06f12; --w-nowall:#4d7a22; --w-text:#8e98a3; --w-mixed:#8e98a3; --w-gate:#b3261e;
  --c-P:#c2410c; --c-E:#17202a; --c-O:#1f5fd0; --c-G:#0d6b76; --c-F:#8a94a0; --c-Q:#7c3aed;
  --font-body:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --font-mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
}
@media (prefers-color-scheme: dark){ :root:not([data-theme="light"]){
  --bg:#0f1419; --surface:#171d25; --fg:#e7ebf0; --muted:#9aa6b2; --line:#2b3542; --soft:#1f2832;
  --accent:#5cbcc6; --accent-ink:#0f1419;
  --w-nwall:#5cbcc6; --w-perception:#98a3af; --w-kwall:#e0a04a; --w-nowall:#8cc25a; --w-text:#7f8a96; --w-mixed:#7f8a96; --w-gate:#f0756a;
  --c-P:#fb923c; --c-E:#e7ebf0; --c-O:#7fb0ff; --c-G:#5cbcc6; --c-F:#8a94a0; --c-Q:#b08cff; color-scheme:dark } }
:root[data-theme="dark"]{
  --bg:#0f1419; --surface:#171d25; --fg:#e7ebf0; --muted:#9aa6b2; --line:#2b3542; --soft:#1f2832;
  --accent:#5cbcc6; --accent-ink:#0f1419;
  --w-nwall:#5cbcc6; --w-perception:#98a3af; --w-kwall:#e0a04a; --w-nowall:#8cc25a; --w-text:#7f8a96; --w-mixed:#7f8a96; --w-gate:#f0756a;
  --c-P:#fb923c; --c-E:#e7ebf0; --c-O:#7fb0ff; --c-G:#5cbcc6; --c-F:#8a94a0; --c-Q:#b08cff; color-scheme:dark }
*{box-sizing:border-box}
body{background:var(--bg);color:var(--fg);font-family:var(--font-body);font-size:15px;line-height:1.5;margin:0;
  padding-block:0 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
.wrap{max-width:1080px;margin:0 auto}
.prose{max-width:68ch}
h1,h2,h3{text-wrap:balance;line-height:1.2;margin:0}
h1{font-size:2.4rem;font-weight:600;letter-spacing:-0.01em}
h2{font-size:1.35rem;font-weight:600;margin-block:48px 10px;padding-top:18px;border-top:1px solid var(--line)}
h3{font-size:1.02rem;font-weight:600;margin-block:22px 8px}
p{margin-block:0 12px}
.eyebrow{font-family:var(--font-mono);font-size:.78rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin-block:40px 10px}
.lede{font-size:1.08rem;max-width:68ch;margin-block:14px 6px}
.meta{display:flex;flex-wrap:wrap;gap:8px 18px;font-family:var(--font-mono);font-size:.8rem;color:var(--muted);margin-block:10px 0}
.cap{font-size:.86rem;color:var(--muted);max-width:68ch;margin-block:6px 0}
.figrow{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px;align-items:start;margin-block:12px}
figure{margin:0;min-width:0}
.chart{width:100%;height:auto;display:block;font-family:var(--font-body)}
.chart .ct{font-size:12.5px;font-weight:600;fill:var(--fg)}
.chart .tk{font-size:10.5px;fill:var(--muted)}
.chart .lg{font-size:11px;fill:var(--fg)}
.chart .ds{font-size:11px;font-weight:600;fill:var(--muted);letter-spacing:.04em;text-transform:uppercase}
.chart .grid{stroke:var(--line);stroke-width:1}
.chart .axis{stroke:var(--muted);stroke-width:1}
.chart .ln{fill:none;stroke-width:2.2;stroke-linejoin:round;stroke-linecap:round}
.chart .pt{stroke:var(--surface);stroke-width:1.2}
.chart .bar{opacity:.95}.chart .bar-light{opacity:.45}
.chart .track{stroke:var(--line);stroke-width:1}
.chart .span{stroke:var(--w-nwall);stroke-width:5;opacity:.35;stroke-linecap:round}
.c-P{stroke:var(--c-P);fill:var(--c-P)} .c-E{stroke:var(--c-E);fill:var(--c-E)} .c-O{stroke:var(--c-O);fill:var(--c-O)}
.c-G{stroke:var(--c-G);fill:var(--c-G)} .c-F{stroke:var(--c-F);fill:var(--c-F)} .c-Q{stroke:var(--c-Q);fill:var(--c-Q)}
.chart .ln.c-E{stroke:var(--c-E)}
.mk-T{fill:var(--surface);stroke:var(--muted);stroke-width:1.6} .mk-P{fill:var(--c-P)} .mk-E{fill:var(--c-E)}
.mk-O{fill:var(--c-O)} .mk-G{fill:var(--c-G)}
.chipwrap{font-family:var(--font-body);font-size:12px;line-height:20px}
.chip{display:inline-block;font-family:var(--font-mono);font-size:.72rem;line-height:1.5;padding:0 7px;border-radius:3px;
  color:var(--accent-ink);background:var(--w-mixed);white-space:nowrap;vertical-align:middle}
.chip-nwall{background:var(--w-nwall)} .chip-perception{background:var(--w-perception)} .chip-kwall{background:var(--w-kwall)}
.chip-nowall{background:var(--w-nowall)} .chip-text{background:transparent;color:var(--muted);border:1px dashed var(--w-text)}
.chip-gate{background:var(--w-gate)}
.verdict{font-size:.84rem;color:var(--muted)}
.tw{overflow-x:auto;margin-block:10px 4px;border:1px solid var(--line);border-radius:4px;background:var(--surface)}
table.data{border-collapse:collapse;width:100%;font-size:.84rem;font-variant-numeric:tabular-nums}
table.data th{font-family:var(--font-mono);font-weight:500;font-size:.72rem;letter-spacing:.03em;text-align:left;color:var(--muted);
  padding:8px 9px;border-bottom:1px solid var(--line);background:var(--soft);white-space:nowrap}
table.data td{padding:5px 9px;border-bottom:1px solid var(--line);white-space:nowrap;font-family:var(--font-mono);font-size:.8rem}
table.data td.tn{font-family:var(--font-body);font-size:.84rem;font-weight:500}
table.data td.note{font-family:var(--font-body);color:var(--muted);white-space:normal;min-width:16ch;font-size:.8rem}
table.data tr:last-child td{border-bottom:0}
td.pos{color:var(--w-nwall)} td.neg{color:var(--muted)} td.bad{color:var(--w-gate);font-weight:600}
tr.r-text td{color:var(--muted)}
.walls{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin-block:14px}
.wall{background:var(--surface);border:1px solid var(--line);border-left:4px solid var(--w);border-radius:4px;padding:12px 14px;min-width:0}
.wall b{display:block;font-size:.95rem;margin-bottom:4px}
.wall p{font-size:.9rem;margin:0}
.wall .rule{font-family:var(--font-mono);font-size:.74rem;color:var(--muted);margin-top:8px}
.rulebox{background:var(--surface);border:1px solid var(--line);border-radius:4px;padding:14px 18px;max-width:72ch;margin-block:14px}
.rulebox ol{margin:8px 0 0 18px;padding:0}.rulebox li{margin-bottom:4px}
.rulebox code,.steps code,p code,li code{font-family:var(--font-mono);font-size:.84em;background:var(--soft);padding:1px 4px;border-radius:3px}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin-block:12px}
.step{background:var(--surface);border:1px solid var(--line);border-radius:4px;padding:12px 14px;min-width:0}
.step b{display:block;margin-bottom:4px}.step p{font-size:.9rem;margin:0}
.kv{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px;font-size:.9rem;max-width:72ch}
.kv dt{font-family:var(--font-mono);font-size:.78rem;color:var(--muted);padding-top:2px}.kv dd{margin:0}
ol.dir{padding-left:22px;max-width:76ch}ol.dir li{margin-bottom:12px}ol.dir li b{display:block}
ol.dir .why{color:var(--muted);font-size:.9rem}
ul.flat{max-width:76ch;padding-left:20px}ul.flat li{margin-bottom:6px}
.prov{font-family:var(--font-mono);font-size:.74rem;color:var(--muted);max-width:100%;word-break:break-all;line-height:1.55}
.prov li{margin-bottom:4px}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px;align-items:start}
.two>*{min-width:0}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
a{color:var(--accent)}
</style>
"""


def page() -> str:
    groups = group_rows()
    n_tasks = sum(len(t) for _, _, t, _ in DATASETS)
    counts = {}
    for _, _, ts, _ in DATASETS:
        for t in ts:
            counts[classify(t)] = counts.get(classify(t), 0) + 1
    gate_walls = sum(1 for _, _, ts, _ in DATASETS for t in ts if "gate wall" in flags(t))

    paper_rows = []
    n_nwall = n_near = n_far = 0
    for name, _, ts, _ in DATASETS:
        nwall = [t for t in ts if classify(t) == "nwall"]
        far = [t for t in nwall if t.O is not None and t.G is not None and gap(t.O, t.G) >= GATE_GAP]
        near = [t for t in nwall if t not in far]
        n_nwall += len(nwall)
        n_near += len(near)
        n_far += len(far)
        paper_rows.append(f"<tr><td class='tn'>{name}</td><td>{len(nwall)}</td><td>{len(near)}</td><td>{len(far)}</td>"
                          f"<td class='note'>{', '.join(t.name for t in far) or '—'}</td></tr>")
    paper_rows.append(f"<tr><td class='tn'>all</td><td>{n_nwall}</td><td>{n_near}</td><td>{n_far}</td><td class='note'></td></tr>")
    paper_table = ("<div class='tw'><table class='data'><thead><tr><th>dataset</th><th>N-wall tasks</th>"
                   f"<th>G within {GATE_GAP:.2f} of O</th><th>gate wall (O − G ≥ {GATE_GAP:.2f})</th><th>which</th></tr></thead><tbody>"
                   + "".join(paper_rows) + "</tbody></table></div>")

    per_dataset_tables = []
    for name, desc, ts, refN in DATASETS:
        has2p = any(t.O is not None for t in ts)
        extra = TWO_PASS_CAP.get(name, "") if has2p else " No two-pass run exists on this dataset yet."
        per_dataset_tables.append(f"<h3>{name} <span class='verdict'>· {desc}</span></h3>"
                                  f"<p class='cap'>Reference N = {refN}.{extra}</p>" + task_table(name, ts, has2p))

    html = f"""<title>Four Walls</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
{CSS}
<div class="wrap">

<p class="eyebrow">Frozen Qwen2.5-VL-7B · fence → gate → read · status 2026-10-20</p>
<h1>Four Walls</h1>
<p class="lede">A frozen vision-language model answers long-video questions from its few evidence frames almost perfectly and loses them as the number of frames N grows. We measured why (the evidence frames' attention share falls as 1/N), built a two-forward method that removes exactly that loss, and classified every task on four datasets by which wall it hits. This page is the state of the evidence and the cells to run next.</p>
<div class="meta"><span>Tal Gorbunov</span><span>branch theory-2</span><span>datasets: VNBench · MMReD · HERBench · MINERVA</span><span>backbones: Qwen2.5-VL 3B/7B/32B · InternVL3.5-8B · Gemma-3-12B</span><span>target: ICML 2027</span></div>

<h2>1. The claim in one figure</h2>
<div class="figrow">
<figure>{FIG_LADDER_ALL}</figure>
<figure>{FIG_LADDER_K56}</figure>
</div>
<p class="cap">VNBench, 1 s needles planted in real footage, frozen Qwen2.5-VL-7B, nothing trained. The dense read falls from 0.84 to 0.69 between 8 and 128 frames. The same model reading only its 1–6 evidence frames scores 0.88, and the two-pass read behind our gate holds 0.87–0.88 at every N, within a point of the oracle gate. On rows with 5–6 needles the dense read collapses to 0.27 while the gated two-pass stays at 0.78. The same gate applied inside the fenced forward (one pass, kept frames cannot attend to each other) stays at 0.48: the loss there was the read geometry, not the gate.</p>

<h2>2. The method, three steps, no training</h2>
<div class="steps">
<div class="step"><b>Fence (forward 1)</b><p>Every frame sits in its own attention block with a per-block position reset. The question is in the shared prefix, so each frame's <code>&lt;|vision_end|&gt;</code> state is a question-conditioned verdict on that frame alone. Nothing crosses between frames.</p></div>
<div class="step"><b>Gate (one vector)</b><p>A logistic probe on that state at layer 20, fitted on evidence labels (one weight vector and a threshold). Frames above threshold are kept; neighbours merge into one frame per needle.</p></div>
<div class="step"><b>Read (forward 2)</b><p>An ordinary forward of prefix + the kept frames, packed at consecutive positions in the official layout. The frozen model decodes the answer. The oracle version of this step (labels as the gate) equals the evidence-only read on every dataset.</p></div>
</div>
<p class="cap">Cost: N frames at ~182 tokens each in forward 1, ~3 frames in forward 2. The model generates the answer; nothing is aggregated outside it.</p>

<h2>3. Four walls</h2>
<p class="prose">Every task gets five readings: <b>T</b> text only, <b>E</b> evidence-only (the labelled frames, no fillers), <b>P</b> the plain dense read of all N frames, <b>O</b> the oracle two-pass, <b>G</b> the two-pass behind our probe. The gaps between them name four different walls, and the paper's claim is about one of them.</p>
<div class="walls">
<div class="wall" style="--w:var(--w-perception)"><b>Perception / reasoning wall</b><p>E is near T. The model cannot do the task even when handed exactly its evidence. N is not being tested.</p><div class="rule">E − T &lt; 0.20</div></div>
<div class="wall" style="--w:var(--w-kwall)"><b>k-wall</b><p>The evidence itself is too many frames: either every frame is evidence (k = N, nothing to gate) or accuracy on the evidence-only read falls with k. This is the model's own aggregation capacity.</p><div class="rule">k = N · or E on k ≥ 5 rows &lt; 0.70</div></div>
<div class="wall" style="--w:var(--w-nwall)"><b>N-wall</b><p>E is high, the dense read is lower, and the oracle recovers it. This is the collapse the mechanism explains and the only place a gate can act.</p><div class="rule">E − T ≥ 0.20 · E − P ≥ 0.10</div></div>
<div class="wall" style="--w:var(--w-gate)"><b>Gate wall</b><p>The oracle recovers it and our probe does not. That is the instrument's recall, not the mechanism.</p><div class="rule">O − G ≥ 0.10</div></div>
</div>
<div class="rulebox"><b>Classification rule, applied in this order to every task</b>
<ol>
<li><b>Text-answerable</b> if T ≥ {TEXT_T:.2f}. Dropped from every claim (the frames are not needed).</li>
<li><b>k-wall</b> if the evidence is the whole video (k = N). E equals P by construction; a gate has nothing to remove.</li>
<li><b>Perception / reasoning wall</b> if E − T &lt; {PERC_GAP:.2f}.</li>
<li><b>N-wall</b> if E − P ≥ {NWALL_GAP:.2f} at the reference N (64 planted for video, 8 for MMReD). Otherwise <b>no wall at this N</b>: the dense read already matches the evidence read, and the N-wall may still appear at larger N.</li>
<li>Flags on top: <b>k-limited</b> if E on rows with ≥ 5 evidence frames is below {KLIM_E:.2f}; <b>gate wall</b> if O − G ≥ {GATE_GAP:.2f}.</li>
</ol>
<p class="cap" style="margin-top:10px">Thresholds were fixed before the tables below were filled. The rule is mechanical so that the exclusions are a rule, not a choice. Across the {n_tasks} tasks it gives {counts.get('nwall', 0)} N-wall, {counts.get('nowall', 0)} no-wall-at-this-N, {counts.get('perception', 0)} perception / reasoning, {counts.get('kwall', 0)} k-wall and {counts.get('text', 0)} text-answerable; {gate_walls} tasks carry a gate-wall flag.</p>
</div>

<h2>4. Applied task by task, pooled by group</h2>
<p class="prose">Unweighted mean of the task accuracies in each group. Reference N = 64 (VNBench, HERBench, MINERVA, planted) and 8 (MMReD, official split).</p>
{group_table(groups)}
<figure style="margin-top:16px"><div class="tw" style="border:0;background:transparent">{dumbbell(groups)}</div></figure>
<p class="cap">The teal band is the N-wall (from P to E). Wherever it is wide the oracle diamond sits on E: the frozen re-read of the evidence frames recovers the evidence-only ceiling on every dataset where the labels are good. Where our triangle falls short of the diamond (HERBench, MINERVA), the probe missed needles. On MMReD's 12 N-wall types the gap is 0.12, and 0.08 of it is one type, final_app: its evidence frame is “the final step”, which no per-frame probe can recognise, and the probe fitted at seq 16 keeps nothing at seq 8.</p>
<p class="prose">Read this way the datasets do not disagree. VNBench is almost pure N-wall, which is why it looks like a clean win. MMReD is half N-wall and a fifth k-wall: its whole-video types have evidence equal to every frame, so E equals P by construction and the model is asked to aggregate over all of them. HERBench is roughly a third N-wall, a third text-answerable and a third perception wall. MINERVA is mostly reasoning wall with a thin N-wall on reading and object recognition. The same thing happens wherever the N-wall term is nonzero: the oracle two-pass recovers the evidence-only accuracy within a point, and on MMReD exactly, because the oracle read and the evidence-only read see the same frames.</p>

<h2>5. Every task, every reading</h2>
<p class="prose">Rows are coloured by the rule's verdict. E−T, E−P and O−G are the three gaps the rule reads. The probe AUC is the per-frame ranking quality of the layer-20 probe, held out.</p>
{''.join(per_dataset_tables)}

<h2>6. Why the N-wall exists: three measurements on the model</h2>
<div class="figrow">
<figure>{FIG_FLIP}<p class="cap">Flip one frame's content and measure the change of the answer-row state. Under softmax attention a single frame's influence must shrink with the number of frames (Hahn, 2020); measured slope 0.43–0.47 in the plain read (the attention sink absorbs part of the budget, so below 1), 0.77 with the question first, and 0.02 behind an oracle-gated fence. Per-block position reset makes the kept blocks identical whatever N was.</p></figure>
<figure>{FIG_SHARE}<p class="cap">The attention photograph at the gate layer: a needle frame draws about twice a filler frame's weight (eˢ = 1.94), so the needles' share of the frame attention is k·eˢ/(k·eˢ + N − k) and falls as 1/N. Prompt and sink hold 0.90–0.94 of the mass at every N. Sharpening cannot fix this: the sink is a fixed-fraction absorber, and the temperature needed at N = 128 collapses everything to retrieval.</p></figure>
</div>
<figure style="max-width:620px">{FIG_GEOM}<p class="cap">What the second forward needs. With the same fitted gate and the same kept frames at N = 128: the kept frames must see each other (fenced 0.51) and sit at packed distances (original positions 0.82, counting 0.53). The question's distance costs little. Any one-forward variant of the method must give the kept frames both.</p></figure>

<h2>7. The gate, as measured</h2>
<div class="tw"><table class="data"><thead><tr><th>dataset (fit rows)</th><th>per-frame acc</th><th>AUC</th><th>recall / spec at the fitted cut</th><th>deployed recall / spec at N = 64</th><th>two-pass G vs O at N = 64</th></tr></thead><tbody>
<tr><td class="tn">VNBench planted N16, by haystack</td><td>0.995</td><td>0.999</td><td>0.997 / 0.995</td><td>0.995 / 0.990</td><td>0.866 vs 0.877</td></tr>
<tr><td class="tn">MMReD seq16 train, by question (deployed; the seq8 5-fold fit gave AUC 0.996)</td><td>0.973</td><td>0.998</td><td>0.959 / 0.983</td><td>0.945 / 0.984 (seq 8: 0.909 / 0.993)</td><td>0.447 vs 0.512 (seq 8: 0.562 vs 0.634)</td></tr>
<tr><td class="tn">HERBench isolated N16, by video</td><td>0.782</td><td>0.765</td><td>0.516 / 0.841</td><td>0.379 / 0.921 (union gate)</td><td>0.513 vs 0.630</td></tr>
<tr><td class="tn">MINERVA planted N16</td><td>0.710</td><td>0.640</td><td>0.407 / 0.775</td><td>0.195 / 0.899 (union gate, no MINERVA labels)</td><td>0.274 vs 0.364</td></tr>
</tbody></table></div>
<p class="cap">Per-frame accuracy on HERBench and MINERVA is mostly the 81 % negatives; recall is the honest column. On VNBench the probe is a splice detector (question-blind AUC 0.996): it works because the needle is an inserted clip. On MMReD it is question-conditioned relevance (question-blind AUC 0.49).</p>
<div class="two">
<div><h3>Why it is supervised, and why that is fine</h3>
<ul class="flat">
<li><b>Ranking is free, the cut is not.</b> The probe's ranking transfers across datasets (leave-one-dataset-out AUC holds), the threshold does not: VNBench fitted on HERBench + MMReD gives recall / spec 0.58 / 0.67, HERBench from the other two 0.92 / 0.21, MINERVA 0.55 / 0.29.</li>
<li><b>Label-free cuts were tried and closed.</b> Reader-derived labels are 2.7–6.5 points per frame worse; rank-and-extend reads 3.4–8 points under the threshold; a self-gate on attention mass is refuted by the share law before running (a threshold set at N = 8 hides every needle at N ≥ 32).</li>
<li><b>Supervision is the field's norm.</b> Sparse RAG (ICLR 2025), the closest method, labels relevance with Gemini and PaLM 2 raters and trains on those labels. Our gate is the instrument; the claim rests on the oracle row.</li>
<li><b>Cost asymmetry.</b> Rows where the gate missed a needle answer at 0.41–0.47, rows with a false frame at 0.69–0.75, exact sets at 0.89. The read tolerates extra frames; it cannot recover a missing one. The next gate design is recall-first.</li>
</ul></div>
<div><h3>What the gate cannot do</h3>
<ul class="flat">
<li>Relevance that is only visible across frames ("the second time this person appears", "the frame after the red car"): the probe scores one frame at a time. No dataset we have tests this; set aside.</li>
<li>HERBench action tasks (AC, FAM, FOM): per-frame AUC never clears 0.76 at any layer or resolution; the union gate is worse than the plain read there. A recall-first budget gate (top-m by rank) is the open design.</li>
<li>Whole-video questions (MMReD k = N): nothing to remove; that is the k-wall and a reader-capacity question.</li>
</ul></div>
</div>

<h2>8. Other sizes and backbones</h2>
<div class="tw"><table class="data"><thead><tr><th>cell</th><th>result</th><th>reading</th></tr></thead><tbody>
<tr><td class="tn">Qwen2.5-VL-32B reads the 7B gate's kept sets (VNBench N = 64)</td><td>0.903 vs 7B 0.866; cnt_edit2 0.34 vs 0.20; cnt_insert1 0.94 vs 0.79</td><td class="note">the k-wall moves with reader size, the N-wall did not need it</td></tr>
<tr><td class="tn">32B evidence-only on the 450 counting rows</td><td>0.762 vs 7B 0.671 (cnt_edit2 0.34 vs 0.21)</td><td class="note">same ceiling as above: the reader, not the gate</td></tr>
<tr><td class="tn">Qwen2.5-VL-3B probe (L27)</td><td>VNBench AUC 0.999 = 7B; MMReD 0.947 vs 0.996</td><td class="note">splices are easy at any size; relevance needs the 7B</td></tr>
<tr><td class="tn">InternVL3.5-8B, Gemma-3-12B: HERBench evidence-only</td><td>same walls (SVA 0.30 / MEGL ≤ 0.28 / MPDR ≤ 0.28 on all three); TSO 0.78 / 0.28, AC 0.80 / 0.78</td><td class="note">the perception walls are the dataset's, the N-wall tasks are shared</td></tr>
<tr><td class="tn">InternVL3.5-8B, Gemma-3-12B: MMReD probe (D4 protocol)</td><td>AUC 0.982 / 0.980 (Qwen 0.998)</td><td class="note">the per-frame verdict state exists in every backbone</td></tr>
<tr><td class="tn">All three backbones, one fenced forward with the oracle gate (VNBench N = 64)</td><td>0.47 / 0.46 / 0.49 vs plain 0.58 / 0.73 / 0.72</td><td class="note">the fence cost is universal; the packed re-read is what removes it</td></tr>
</tbody></table></div>

<h2>9. The leaderboard-comparable row</h2>
<div class="two">
<figure>{FIG_UNIFORM}</figure>
<div><div class="tw"><table class="data"><thead><tr><th>VNBench official circular score (all four option orders)</th><th>N = 64</th><th>N = 256 merged</th></tr></thead><tbody>
<tr><td class="tn">published Qwen2-VL-7B (1 fps, 224 px)</td><td>0.338</td><td>–</td></tr>
<tr><td class="tn">frozen 7B, plain dense read</td><td>0.556</td><td>–</td></tr>
<tr><td class="tn">frozen 7B, two-pass behind our gate</td><td>0.677</td><td>0.821</td></tr>
<tr><td class="tn">32B reads the 7B gate's kept sets</td><td>0.695</td><td>0.841</td></tr>
</tbody></table></div>
<p class="cap">Circular = all four option orders right. A majority vote over the four orders recovers almost all of the circular loss (0.841 → 0.887 at N = 256), so what remains is the reader's option-order sensitivity, not the gate.</p></div>
</div>

<h2>10. Which paper this is: measurement, not method</h2>
<p class="prose">Two facts set the scope. No dataset here tests one thing: every benchmark mixes dilution, aggregation and perception, and the rule above is what separates them task by task. And the gate does not deliver on most N-wall tasks. Of the {n_nwall} tasks the rule calls N-wall, the probe-gated read reaches the oracle on {n_near} and falls behind it by {GATE_GAP:.2f} or more on {n_far}.</p>
{paper_table}
<p class="prose">The split follows where per-frame relevance is linearly readable from the frozen model. On planted splices and rendered rooms it is (probe AUC 0.99 and above); on egocentric and long real footage it is not (AUC 0.64–0.77), and no threshold choice repairs a ranking. The budget gate below tests the cut, but with that ranking it cannot reach the oracle, and the model's own per-frame yes/no already failed as a gate in the unit baseline. A second reason the absolute numbers are low outside VNBench has nothing to do with the gate: those tasks carry perception and k-wall content on top of the N-wall, so even the oracle sits at 0.5–0.8, and MMReD's growing-k types fall from 0.8 to 0.3 under the oracle as k grows with N. The decomposition accounts for both; the size ladder says what moves the second.</p>
<div class="two">
<div><h3>The measurement paper (this page)</h3>
<ul class="flat">
<li><b>Claim.</b> On evidence-sparse questions the length loss of a frozen VLM is dilution of the evidence share; it follows a law measured once at one N; restoring the share removes it exactly; what remains is an aggregation capacity that scales with the model, not with the length.</li>
<li><b>Evidence.</b> The headline column is O, the knockout: O = E on every N-wall task, within a point on real footage and exactly on MMReD to seq 128. The share law and the fixed-fraction sink rule out sharpening; the read-geometry ablation rules out "fewer tokens"; the 3B / 7B / 32B ladder separates the k-wall from the N-wall. G is a feasibility demonstration on {n_near} of {n_nwall} tasks and a measured limit on {n_far}, reported with its failure table.</li>
<li><b>What the mixed datasets are.</b> The subject, not a nuisance: which long-video questions test length at all, which test the reader's capacity, and which test perception. A third of HERBench is text-answerable or perception-bound; MINERVA is mostly reasoning; VNBench is almost pure N-wall; MMReD has seven clean fixed-k types and twelve whose evidence grows with N.</li>
<li><b>Risk.</b> Reviewers who want a method with gains. The answer is the first sentence of the abstract: this is a diagnosis with a knockout, and the method is the instrument.</li>
</ul></div>
<div><h3>A method paper (not this page)</h3>
<ul class="flat">
<li><b>What it would need.</b> A relevance scorer that works on real footage: a trained per-frame scorer or a larger judge, since the frozen model's linear probe and its own yes/no both fail there. That is a new project.</li>
<li><b>Novelty.</b> Thin against Sparse RAG, Superposition Prompting and Block-Attention, which already gate frozen readers with supervised relevance; the fence mask has its own precedent. The wiring is not ours and the paper could not say otherwise.</li>
<li><b>Absolute accuracy.</b> Would still be capped by the k-wall and the perception wall on every dataset but VNBench; a better gate changes G toward O, and O is already measured.</li>
<li><b>Verdict.</b> Not the paper to write for ICML 2027. If absolute accuracy has to carry a paper, we do not have it, and the gate is not the way to get it.</li>
</ul></div>
</div>
<p class="prose"><b>Recommendation.</b> Write the measurement paper. VNBench and MMReD's seven fixed-k types are the clean N-wall suite where both O and G are shown at every N; HERBench and MINERVA are the audit, which questions test length and where the probe fails and why. The gate keeps its own row and its own failure table and claims nothing beyond them.</p>

<h3>Benchmarks to add to the N-wall suite</h3>
<p class="prose">The N-wall needs five things from a benchmark: real footage; questions whose evidence is a few frames; a model that answers from those frames (E high, T low); <b>per-question evidence annotations</b>, so that E and O exist; and a way to vary N with the evidence held fixed. The planted protocol supplies the last for any dataset that supplies the fourth, and most long-video benchmarks fail the fourth. The shortlist is the set that annotate their evidence.</p>
<div class='tw'><table class='data'><thead><tr><th>benchmark</th><th>evidence annotation</th><th>k</th><th>footage</th><th>N axis</th><th>what the rule will say</th><th>priority</th></tr></thead><tbody>
<tr><td class='tn'><a href="https://openaccess.thecvf.com/content/CVPR2025/html/Ye_Re-thinking_Temporal_Search_for_Long-Form_Video_Understanding_CVPR_2025_paper.html">LV-Haystack</a> (Ye et al., CVPR 2025)</td><td class='note'>human keyframes, 1–5 per query among tens of thousands of frames; 3,874 instances in the CVPR release, 15,092 and 480 h in the later one</td><td>1–5</td><td class='note'>hour-scale egocentric</td><td class='note'>planted: keyframes plus fillers from the same video</td><td class='note'>N-wall by construction. The paper's "human keyframes vs sampled" gap is O − P in print; temporal F1 is the field's gate metric, so the probe gets a comparable row</td><td>1</td></tr>
<tr><td class='tn'><a href="https://arxiv.org/abs/2407.15754">LongVideoBench</a> (Wu et al., NeurIPS 2024)</td><td class='note'>referring reasoning: every question names a referred context inside the video; 6,678 MCQ, 17 categories. The JSON layout of the referred context is to be checked on download</td><td>a segment</td><td class='note'>web videos with subtitles, up to 1 h</td><td class='note'>planted from the referred context; the official frame budget gives a second, uniform axis</td><td class='note'>a text-answerable slice from the subtitles; P comparable to the leaderboard</td><td>2</td></tr>
<tr><td class='tn'><a href="https://openaccess.thecvf.com/content/CVPR2024/papers/Xiao_Can_I_Trust_Your_Answer_Visually_Grounded_Video_Question_Answering_CVPR_2024_paper.pdf">NExT-GQA</a> (Xiao et al., CVPR 2024)</td><td class='note'>10.5K start / end timestamps on NExT-QA validation and test, each checked to be key to the answer</td><td>a segment</td><td class='note'>short, about 44 s</td><td class='note'>fillers from other videos, as the VNBench haystacks</td><td class='note'>causal and temporal questions with a strong language prior: the rule will drop a text-answerable slice, which is itself a result</td><td>3</td></tr>
<tr><td class='tn'>Visual Haystacks (image sets)</td><td class='note'>needle images among up to thousands</td><td>1–3</td><td class='note'>images, not video</td><td class='note'>the set size</td><td class='note'>a published degradation with set size; shows the decomposition is about units, not frames</td><td>cross-check</td></tr>
<tr><td class='tn'>MLVU (already on /rg)</td><td class='note'>positions only for the synthetic needle subset; action count and action order carry no evidence annotation</td><td>1</td><td class='note'>mixed</td><td class='note'>—</td><td class='note'>no E or O outside the needle subset</td><td>weak</td></tr>
</tbody></table></div>
<p class="cap">Not usable for this claim: Video-MME, EgoSchema, HourVideo, MVBench. None annotates the evidence per question, so the oracle knockout cannot be run. EgoSchema's certificate length measures how much video must be watched, which is the k-wall, not the N-wall.</p>
<p class="prose">Plan: add LV-Haystack and LongVideoBench. Each is about two days of adapter and staging work on the HERBench pattern plus roughly 15 GPU-h for T, E, the plain ladder and the oracle ladder, before any gate. Run the rule first: the fraction of questions that come out N-wall is the first number worth having, and it decides whether the dataset joins the clean suite or the audit. NExT-GQA only if those two leave time.</p>

<h2>11. Directions from here</h2>
<p class="cap">Done since the 2026-10-17 status: the MMReD two-pass ladder, oracle and probe-gated, at seq 8 / 16 / 32 / 64 / 128 (jobs 231593–231597 and 231609–231613, about 20 GPU-h). Overall P 0.52 / 0.42 / 0.35 / 0.28 / 0.22, O 0.63 / 0.60 / 0.54 / 0.51 / 0.44, G 0.56 / 0.55 / 0.48 / 0.45 / 0.37. The seven one-frame types hold at E at every N (four of them at 1.00 against a plain read of 0.12–0.52 at seq 128); the twelve types whose evidence set grows with N (0.15–0.6 of the frames) fall with k, so they are N-walls at seq 8 and k-walls at seq 128; the five whole-video types equal P. On every row where the probe kept exactly the labelled frames the answer equals the oracle's, at every N, so the probe's cost is its kept set alone: a constant 0.05–0.07. Its one systematic miss is final_app (section 5). Table and figure: <code>outputs/scaleup/mmred/qwen2.5-vl-7b/s4_method/LADDER.md</code>, <code>LADDER.png</code>; log: <code>outputs/scaleup/STATE.md</code>.</p>
<p class="prose">In priority order. Each names the cell, what it settles, and a rough cost; none is started.</p>
<ol class="dir">
<li><b>LV-Haystack and LongVideoBench into the N-wall suite.</b><span class="why">The two public benchmarks that annotate their evidence per question (section 10, shortlist). T, E, the plain ladder and the oracle ladder on each, the rule applied before any gate. About two days of adapter work and 15 GPU-h per dataset.</span></li>
<li><b>Recall-first budget gate for HERBench and MINERVA.</b><span class="why">Replace the threshold by top-m frames per question with m inside the read's capacity (fit one scalar on gold answers, no frame labels). Tests whether the gate wall is the cut rather than the ranking, which the transfer fits say. Needs the capacity curve of the read first (read oracle sets padded with 0 … 16 random frames, ~5 GPU-h), then the gate itself (~4 GPU-h).</span></li>
<li><b>Label-source ablation, Sparse-RAG style.</b><span class="why">Auto-label frames with the 32B as rater and Gemma as critic, refit the probe, compare to human labels on all three datasets. Removes the human-label dependency from the method statement. About 10 GPU-h.</span></li>
<li><b>32B plain dense read on VNBench planted N = 64.</b><span class="why">Shows the N-wall exists at 32B too, so the reader swap is a k-wall lever and not a replacement for the gate. Command assembled, ~3 GPU-h; the N ladder is ~12 more.</span></li>
<li><b>Enumeration-format counting on the packed re-read.</b><span class="why">List the matching kept frames, then count. Training-free lever on the k-limited rows (cnt_insert1 k ≥ 5 at 0.60–0.69). About 2 GPU-h.</span></li>
<li><b>Paper structure.</b><span class="why">Part one, the N-wall: dilution by non-evidence frames, the influence slope, the share law, the oracle recovery on four datasets, the read-geometry ablation. Part two, the k-wall: what remains once the units are the evidence, with reader size as the only lever found. The gate is reported as the instrument with its own row and its own failure table.</span></li>
</ol>
<h3>Closed, do not reopen</h3>
<ul class="flat">
<li>Training the read: the frozen packed re-read is at the evidence-only ceiling; the week-1 "read must be trained" was the fenced read.</li>
<li>Threshold-free reads (rank-and-extend, judge-stopped): 3.4–8 points under the threshold at equal or higher cost.</li>
<li>Self-gating from attention mass or a sharpened softmax: refuted by the share law and the sink measurement.</li>
<li>Relational / set-level gating: no dataset we have requires it; revisit only with a planted relational benchmark.</li>
<li>Soft professor vectors, learned carriers, scratchpads, recurrent heads: retired, all reproducible from <code>legacy/v1/</code>.</li>
</ul>

<h2>12. Where things are</h2>
<dl class="kv">
<dt>branch</dt><dd><code>theory-2</code>; uncommitted: <code>core/backbones/</code>, <code>experiments/evaluate.py</code> (two-pass, <code>--kept-from</code>, positions), <code>experiments/gate_fit.py</code>, <code>docs/GATE_DESIGN_2026-10-14.md</code>, <code>docs/gate_design_2026-10-14/</code>, <code>outputs/scaleup/STATE.md</code>.</dd>
<dt>read first</dt><dd><code>docs/GATE_DESIGN_2026-10-14.md</code> (design verdict and prior art), <code>docs/gate_design_2026-10-14/oracle_vs_gate_tables.md</code> (every number here with its run dir), <code>docs/gate_design_2026-10-14/sprint_results.md</code> (the 24 h sprint, job ids).</dd>
<dt>data</dt><dd>moved by the admins on 2026-10-15 from <code>/rg/shocher_prj/lab_data/</code> to <code>/rg/shocher_prj/share/</code>; the 13 <code>data/*</code> symlinks are relinked, the tracked docs still cite the old path.</dd>
<dt>submitting</dt><dd><code>.claude/skills/sbatch-submit/</code>; wrappers <code>sbatch/evaluate.sbatch</code>, <code>sbatch/scaleup_cells.sbatch</code>, <code>sbatch/unit_baseline.sbatch</code>; planted-N staging via <code>STAGE=0</code> reads /rg directly.</dd>
</dl>
<h3>Provenance (Qwen2.5-VL-7B unless stated)</h3>
<ul class="prov">
<li>VNBench: outputs/scaleup/vnbench/qwen2.5-vl-7b/s1u_unit/TABLE.md (T, E) · s1_eval/native_mp151200/planted_N{{8..128}}/plain · s4_method/native_mp151200/planted_N{{8..128}}/twopass_{{oracle,foldA,foldB}} · s3_model/…/gated_fold* (one-forward) · s4_method/TWOPASS_UNIFORM.md · s5_photo/SHARE_LAW.md · s2_gate/fits/heldout_fit{{A,B}}.csv · vnbench4/…/CIRCULAR_*.md · qwen2.5-vl-32b/s4_method/…/twopass_read7b_* and s1u_unit/E_frame_lo</li>
<li>MMReD: outputs/scaleup/mmred/qwen2.5-vl-7b/s1u_unit/TABLE_seq8.md (T, E, F(N8), E by k) · outputs/diag/fits/layers28_seq8_train_5fold.csv (probe AUC) · outputs/diag/INDEX.md D1 (flip ladder, fits/alpha.json) · {{internvl3.5-8b,gemma-3-12b}}/s4_fit/d4_fenced_qfirst_N8-16.csv · s4_method/seq_len_{{8,16,32,64,128}}_test/twopass_{{oracle,L20seq16}} (O, G; LADDER.md, LADDER.png) · s2_gate/fits/gate_L20_seq16train.npz (the deployed probe, save_L20_seq16train.json)</li>
<li>HERBench: outputs/scaleup/herbench/qwen2.5-vl-7b/s1u_unit/TABLE.md · s1_eval/native_mp1003520/planted_N64/plain/20261015_020726_* · s4_method/native_mp1003520/planted_N64/twopass_{{oracle,union}} · s2_fit/layers28_isolated_N16_mp1003520_5fold.csv · {{internvl3.5-8b,gemma-3-12b}}/s1u_unit</li>
<li>MINERVA: outputs/scaleup/minerva/qwen2.5-vl-7b/s1u_unit/TABLE.md · s1_eval/native_mp1003520/planted_N64/plain/20261015_002120_* · s4_method/native_mp1003520/planted_N64/twopass_{{oracle,union}} · s2_fit/planted_N16_5fold.csv</li>
<li>Read geometry: docs/GATE_DESIGN_2026-10-14.md §"Read geometry" (jobs 181245–181254) · s4_method/TWOPASS_POSITIONS.md</li>
</ul>
</div>
"""
    return html


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT, help="where the HTML page is written")
    args = parser.parse_args()
    args.out.write_text(page())
    groups = group_rows()
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")
    for g in groups:
        print(f"{g['dataset']:9s} {g['title'][:44]:44s} n={g['n']:2d} T={f2(g['T'])} E={f2(g['E'])} P={f2(g['P'])} "
              f"O={f2(g['O'])} G={f2(g['G'])} -> {g['cls']} {g['flags']}")
    print()
    for name, _, ts, _ in DATASETS:
        print(name, {t.name: (CLASS_SHORT[classify(t)], flags(t)) for t in ts})


if __name__ == "__main__":
    main()
