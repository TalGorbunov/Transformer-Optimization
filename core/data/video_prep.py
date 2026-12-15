"""What data preparation needs of the video benchmarks and an experiment does not (restructure step R12; moved,
bodies unchanged, from core/data/videoqa.py): the evidence-timestamp parsers of the three annotation formats
(HERBench lite_v2 metadata, MINERVA reasoning traces, VNBench needle times), the annotation's task string -> our
task code, and the planner of the stored evidence units (unit_grid, negative_centres, plan_units: the schema of
units_native/<qid>/units.json). experiments/prepare_video.py is the caller; the run-time reader of what it writes
is core/data/videoqa.py (its docstring is the layout spec). Pinned by tests/test_data_videoqa.py.
"""
from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .videoqa import HERBENCH_TASKS, MINERVA_SKILLS, NEEDLE_DUR, POINT_OFFSET, UNIT_HALF, Interval

UNIT_STEP = 0.5                 # s between the stored frames of a point unit (and of every negative)
HARD_GAP = 2.0                  # s between the padded evidence interval and the hard negative's grid
EASY_MIN_DIST = 5.0             # s: an easy negative's grid stays this far from every evidence interval
NEG_MARGIN = 1.0                # s: evidence intervals are padded by this before a negative is tested against them
RANGE_TOL = 0.1                 # s: a range unit's grid may overhang [a, b] by this (annotations are 0.1 s coarse)
HERBENCH_CODE = {v: k for k, v in HERBENCH_TASKS.items()}      # the annotation's task_type -> our code
MINERVA_CODE = {v: k for k, v in MINERVA_SKILLS.items()}


# ------------------------------------------------------------------ timestamps

def parse_hms(s: str) -> float:
    """'M:SS:mmm' (HD-EPIC, colon before the milliseconds) | 'MM:SS.s' | 'HH:MM:SS.mmm' | 'MM:SS'
    | 'H:MM:SS' -> seconds."""
    parts = str(s).strip().split(":")
    if len(parts) == 3 and len(parts[2]) == 3 and "." not in parts[2] and parts[2].isdigit():
        m, sec, ms = parts
        return int(m) * 60 + int(sec) + int(ms) / 1000.0
    if len(parts) == 3:
        h, m, sec = parts
        return int(h) * 3600 + int(m) * 60 + float(sec)
    if len(parts) == 2:
        m, sec = parts
        return int(m) * 60 + float(sec)
    raise ValueError(f"unparseable timestamp {s!r}")


def parse_range(s: str) -> Interval:
    """'MM:SS-MM:SS' | 'MM:SS.s-MM:SS.s' | 'HH:MM:SS.mmm - HH:MM:SS.mmm' -> (t0, t1), ordered."""
    a, b = re.split(r"\s*-\s*", str(s).strip(), maxsplit=1)
    t0, t1 = parse_hms(a), parse_hms(b)
    return (min(t0, t1), max(t0, t1))


def parse_herbench_evidence(code: str, meta: Dict[str, Any]) -> Tuple[str, List[Interval]]:
    """(kind, intervals) from a lite_v2 row's metadata (schema verified 2026-09-23):
    AC/ASII/FAM/FOM  required_timestamps: ['M:SS:mmm', ...]           -> points
    AGAR/AGBI/AGLT   required_timestamps: 'MM:SS-MM:SS'               -> one range
    MEGL/MPDR        required_timestamps: ['HH:MM:SS.mmm - HH:MM:SS.mmm', ...] -> ranges
    SVA/TSO          timestamps: ['MM:SS.s-MM:SS.s', ...]             -> ranges (SVA: distorted shots included)
    RLPC             required_timestamps: 'All'                       -> all"""
    if code in ("AC", "ASII", "FAM", "FOM"):
        ts = meta["required_timestamps"]
        return "points", [(parse_hms(t), parse_hms(t)) for t in ts]
    if code in ("AGAR", "AGBI", "AGLT"):
        return "ranges", [parse_range(meta["required_timestamps"])]
    if code in ("MEGL", "MPDR"):
        return "ranges", [parse_range(t) for t in meta["required_timestamps"]]
    if code in ("SVA", "TSO"):
        return "ranges", [parse_range(t) for t in meta["timestamps"]]
    if code == "RLPC":
        assert str(meta["required_timestamps"]).lower() == "all", meta
        return "all", []
    raise ValueError(f"unknown HERBench task code {code!r}")


_TS = r"(?<![\d:])(?:\d{1,2}:)?\d{1,2}:\d{2}(?![\d:])"
_RANGE = re.compile(rf"(?:from|between)?\s*({_TS})\s*(?:-|–|—|to|and|through)\s*({_TS})", re.IGNORECASE)
_POINT = re.compile(_TS)


def parse_minerva_evidence(reasoning: str, duration: Optional[float] = None) -> Tuple[str, List[Interval]]:
    """Timestamps inside a MINERVA reasoning trace: 'from 00:04 to 00:08' / '00:09-00:33' ->
    ranges, lone 'at 01:08' -> points; ordered by time, de-duplicated; > duration + 1 s dropped."""
    text = str(reasoning)
    ivs: List[Interval] = []
    spans: List[Tuple[int, int]] = []
    for m in _RANGE.finditer(text):
        a, b = parse_hms(m.group(1)), parse_hms(m.group(2))
        if b < a:                       # "x and y" that are not a range
            ivs += [(a, a), (b, b)]
        else:
            ivs.append((a, b))
        spans.append(m.span())
    for m in _POINT.finditer(text):
        if any(s <= m.start() < e for s, e in spans):
            continue
        t = parse_hms(m.group(0))
        ivs.append((t, t))
    if duration is not None:
        ivs = [iv for iv in ivs if iv[0] <= duration + 1.0]
    ivs = sorted(set(ivs))
    if not ivs:
        return "none", []
    kinds = {"points" if a == b else "ranges" for a, b in ivs}
    return ("mixed" if len(kinds) == 2 else kinds.pop()), ivs


def parse_vnbench_evidence(needle_time: Sequence[float]) -> Tuple[str, List[Interval]]:
    """One range [t, t + NEEDLE_DUR] per needle start, sorted. `needle_time` is in the mp4's own timeline (an
    insert needle lengthens the video by 1 s; the annotation's `length` is the haystack's and is NOT the
    mp4 duration), so nothing is clamped here: process_video / unit_grid clamp with the decoded duration."""
    ivs = sorted((float(t), float(t) + NEEDLE_DUR) for t in needle_time)
    return ("ranges", ivs) if ivs else ("none", [])


# ------------------------------------------------------------------ evidence units

def unit_grid(interval: Interval, duration: float) -> Tuple[float, float, List[Tuple[int, float]]]:
    """The stored grid of one evidence unit: (centre, step, [(offset j, time)]). A point t gets
    centre t + 0.3 s (the planted frame's own time), step 0.5 s, j in -4..4 (9 frames), clamped to
    the video. A range [a, b] gets centre = midpoint and step = max(0.5 s, (b - a) / 8) so j = +-4
    are the ends; offsets whose time leaves [a - 0.1, b + 0.1] are dropped (a 1 s shot keeps
    j = -1, 0, 1). j = 0 is always present, so unit "frame" is exactly the planted frame."""
    a, b = float(interval[0]), float(interval[1])
    end = max(0.0, float(duration) - 0.05)
    if a == b:
        centre = min(max(a + POINT_OFFSET, 0.0), end)
        step = UNIT_STEP
        lo, hi = 0.0, end
    else:
        centre = min(max(0.5 * (a + b), 0.0), end)
        step = max(UNIT_STEP, (b - a) / (2 * UNIT_HALF))
        lo, hi = max(0.0, a - RANGE_TOL), min(end, b + RANGE_TOL)
    grid = [(j, centre + j * step) for j in range(-UNIT_HALF, UNIT_HALF + 1)
            if lo - 1e-9 <= centre + j * step <= hi + 1e-9]
    assert any(j == 0 for j, _ in grid), (interval, duration)
    return centre, step, grid


def _clear(centre: float, intervals: Sequence[Interval], duration: float, dist: float) -> bool:
    """A point-style grid centred here (+- UNIT_HALF * UNIT_STEP) lies inside the video and at least
    `dist` from every evidence interval."""
    half = UNIT_HALF * UNIT_STEP
    if centre - half < 0.0 or centre + half > float(duration):
        return False
    return all(centre + half <= a - dist or centre - half >= b + dist for a, b in intervals)


def negative_centres(unit_iv: Interval, intervals: Sequence[Interval], duration: float, seed: str
                     ) -> Dict[str, Optional[float]]:
    """Centres of the two negative grids of one evidence unit (point-style grids, 0.5 s step,
    +-2 s). `hard`: the grid starts HARD_GAP after the unit's interval (centre = b + 2 + HARD_GAP),
    or ends HARD_GAP before it; None when neither side fits in the video and clear of every
    evidence interval of the question padded by NEG_MARGIN. `easy`: a seeded uniform centre whose
    grid stays >= EASY_MIN_DIST from every interval; None when 500 draws find none (an interval
    that covers the clip)."""
    a, b = float(unit_iv[0]), float(unit_iv[1])
    half = UNIT_HALF * UNIT_STEP
    out: Dict[str, Optional[float]] = {"hard": None, "easy": None}
    for c in (b + half + HARD_GAP, a - half - HARD_GAP):
        if _clear(c, intervals, duration, NEG_MARGIN):
            out["hard"] = c
            break
    rng = random.Random(seed)
    lo, hi = half, float(duration) - half
    if hi > lo:
        for _ in range(500):
            c = rng.uniform(lo, hi)
            if _clear(c, intervals, duration, EASY_MIN_DIST):
                out["easy"] = round(c, 3)
                break
    return out


def plan_units(qid: str, intervals: Sequence[Interval], duration: float, seed: int = 0) -> Dict[str, Any]:
    """What experiments/prepare_video.py --stage units decodes for one question (pure; no I/O):
    per evidence unit (sorted by time) its stored grid and, when they exist, its hard and easy
    negative grids. The schema of units_native/<qid>/units.json."""
    ivs = sorted((float(a), float(b)) for a, b in intervals)
    units: List[Dict[str, Any]] = []
    dropped = {"hard": 0, "easy": 0}
    for i, iv in enumerate(ivs):
        centre, step, grid = unit_grid(iv, duration)
        units.append({"uid": f"u{i:02d}_pos", "unit": i, "kind": "pos", "interval": list(iv), "centre": centre,
                      "step": step, "offsets": [j for j, _ in grid], "times": [round(t, 3) for _, t in grid]})
        for kind, c in negative_centres(iv, ivs, duration, f"{seed}:{qid}:{i}").items():
            if c is None:
                dropped[kind] += 1
                continue
            units.append({"uid": f"u{i:02d}_{kind}", "unit": i, "kind": kind, "interval": None, "centre": c,
                          "step": UNIT_STEP, "offsets": list(range(-UNIT_HALF, UNIT_HALF + 1)),
                          "times": [round(c + j * UNIT_STEP, 3) for j in range(-UNIT_HALF, UNIT_HALF + 1)]})
    return {"qid": qid, "duration": float(duration), "k": len(ivs), "units": units, "dropped": dropped}
