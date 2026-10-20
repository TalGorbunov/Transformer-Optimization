#!/usr/bin/env python3
"""Sprint cell D4: would content-defined events isolate the evidence? Statistics on EXISTING captures (CPU).

Per question, frames in temporal order; the per-frame feature is the captured state (slot = the block's
end token, pool = the mean image-token state) at one layer; d_t = cosine distance between frames t and
t+1; a cut where d_t > mean + z * sd of that question's own distances (label-free, per video); segments
longer than `cap` frames are split. Reported per (feature, layer, z, cap):
  M/N              segments per frame (how much the unit count shrinks)
  boundary recall  fraction of evidence <-> non-evidence transitions that are cuts
  evid purity      fraction of evidence frames whose segment holds evidence frames only
  mixed segments   fraction of segments holding both evidence and non-evidence frames
  evid merge       fraction of adjacent evidence-evidence pairs NOT cut (a multi-frame needle stays one unit)
Usage: python segment_stats.py --capture <run dir> --features slot --layers 12 20 24 --z 1 2 3 --cap 4 8 --out <md>
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


def cosine_distance_adjacent(F: np.ndarray) -> np.ndarray:
    """1 - cos between consecutive rows of F [T, H]; length T-1."""
    F = np.nan_to_num(F.astype(np.float32), nan=0.0, posinf=65504.0, neginf=-65504.0)
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
    return 1.0 - (F[:-1] * F[1:]).sum(1)


def cuts_from_distances(d: np.ndarray, z: float) -> np.ndarray:
    """Boolean per gap: cut after frame t. A question with fewer than 3 gaps gets no cut."""
    if len(d) < 3:
        return np.zeros(len(d), dtype=bool)
    return d > d.mean() + z * d.std()


def segment_ids(cuts: np.ndarray, cap: int) -> np.ndarray:
    """Segment index per frame from the gap cuts, splitting any segment longer than cap frames."""
    seg = np.zeros(len(cuts) + 1, dtype=int)
    current, length = 0, 1
    for t, cut in enumerate(cuts):
        if cut or length >= cap:
            current += 1
            length = 0
        seg[t + 1] = current
        length += 1
    return seg


def question_stats(y: np.ndarray, seg: np.ndarray, cuts: np.ndarray) -> Dict[str, float]:
    transitions = y[:-1] != y[1:]
    evid_pairs = (y[:-1] == 1) & (y[1:] == 1)
    out = {
        "n_frames": len(y),
        "n_segments": int(seg.max()) + 1,
        "transitions": int(transitions.sum()),
        "transitions_cut": int((transitions & cuts).sum()),
        "evid_pairs": int(evid_pairs.sum()),
        "evid_pairs_kept": int((evid_pairs & ~cuts).sum()),
        "evid_frames": int(y.sum()),
    }
    pure_evid_frames = 0
    mixed = 0
    for s in range(out["n_segments"]):
        members = y[seg == s]
        if members.min() != members.max():
            mixed += 1
        elif members[0] == 1:
            pure_evid_frames += len(members)
    out["evid_frames_pure"] = pure_evid_frames
    out["mixed_segments"] = mixed
    return out


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, float]:
    tot = defaultdict(float)
    for r in rows:
        for k, v in r.items():
            tot[k] += v
    return {
        "questions": len(rows),
        "M_over_N": tot["n_segments"] / max(tot["n_frames"], 1),
        "boundary_recall": tot["transitions_cut"] / max(tot["transitions"], 1),
        "evid_purity": tot["evid_frames_pure"] / max(tot["evid_frames"], 1),
        "mixed_segments": tot["mixed_segments"] / max(tot["n_segments"], 1),
        "evid_merge": tot["evid_pairs_kept"] / max(tot["evid_pairs"], 1) if tot["evid_pairs"] else float("nan"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", type=Path, required=True, help="a gate_capture run dir (capture.npz + meta.json)")
    ap.add_argument("--features", choices=["slot", "pool"], default="slot")
    ap.add_argument("--layers", nargs="+", type=int, default=[12, 20, 24])
    ap.add_argument("--z", nargs="+", type=float, default=[1.0, 2.0, 3.0])
    ap.add_argument("--cap", nargs="+", type=int, default=[4, 8])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    z = np.load(args.capture / "capture.npz", allow_pickle=False)
    meta = json.loads((args.capture / "meta.json").read_text())
    key = "P" if args.features == "pool" else "X"
    if key not in z.files:
        raise SystemExit(f"{args.capture} has no {key} array (features={args.features})")
    layers = z["layers"].tolist()
    qid, qtype, frame, is_evid = z["qid"], z["qtype"], z["frame"], z["is_evid"].astype(int)
    order_by_q: Dict[str, np.ndarray] = {}
    for q in np.unique(qid):
        idx = np.where(qid == q)[0]
        order_by_q[str(q)] = idx[np.argsort(frame[idx])]
    lines = [f"# Segmentation statistics (sprint D4) on `{args.capture}`", "",
             f"arm {meta.get('arm')}, features {args.features}, {len(order_by_q)} questions, {len(qid)} frames, "
             f"positive rate {is_evid.mean():.3f}. Cut rule: d_t > mean + z * sd of the question's adjacent cosine distances; "
             "segments longer than cap are split.", "",
             "| layer | z | cap | M/N | boundary recall | evid purity | mixed segments | evid merge |",
             "|---|---|---|---|---|---|---|---|"]
    csv_rows = []
    per_task_lines = []
    F_every_layer = z[key]                      # one read of the (float16) array; npz re-reads on every access
    for L in args.layers:
        li = layers.index(L)
        F_all = F_every_layer[:, li, :]
        dist_by_q = {q: cosine_distance_adjacent(F_all[idx]) for q, idx in order_by_q.items()}
        for zz in args.z:
            for cap in args.cap:
                rows, by_task = [], defaultdict(list)
                for q, idx in order_by_q.items():
                    cuts = cuts_from_distances(dist_by_q[q], zz)
                    seg = segment_ids(cuts, cap)
                    st = question_stats(is_evid[idx], seg, cuts)
                    rows.append(st)
                    by_task[str(qtype[idx[0]])].append(st)
                a = aggregate(rows)
                lines.append(f"| {L} | {zz:g} | {cap} | {a['M_over_N']:.3f} | {a['boundary_recall']:.3f} | {a['evid_purity']:.3f} | "
                             f"{a['mixed_segments']:.3f} | {a['evid_merge']:.3f} |")
                csv_rows.append({"layer": L, "z": zz, "cap": cap, "task": "all", **a})
                for task, trows in sorted(by_task.items()):
                    t = aggregate(trows)
                    csv_rows.append({"layer": L, "z": zz, "cap": cap, "task": task, **t})
                    if L == args.layers[0] and zz == args.z[-1] and cap == args.cap[-1]:
                        per_task_lines.append(f"| {task} | {t['questions']} | {t['M_over_N']:.3f} | {t['boundary_recall']:.3f} | "
                                              f"{t['evid_purity']:.3f} | {t['mixed_segments']:.3f} | {t['evid_merge']:.3f} |")
    lines += ["", f"Per task at layer {args.layers[0]}, z {args.z[-1]:g}, cap {args.cap[-1]}:", "",
              "| task | questions | M/N | boundary recall | evid purity | mixed segments | evid merge |", "|---|---|---|---|---|---|---|"]
    lines += per_task_lines
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    with args.out.with_suffix(".csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        for r in csv_rows:
            w.writerow(r)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
