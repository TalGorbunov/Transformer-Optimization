"""MMReD two-pass ladder: P(N) from the plain grid runs, E from the unit tables, O(N)/G(N) from the two-pass runs
(when present), the page's class per type, the pre-registered crossing N, and the gate decomposition (exact-set rate,
agreement with the oracle on exact-set rows, per-type gate_fp / gate_fn). Prints markdown; --out writes it.

Example: python ladder_table.py --out outputs/scaleup/mmred/qwen2.5-vl-7b/s4_method/LADDER.md
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from experiments.figs.four_walls import MMRED, CLASS_SHORT, classify, gap, NWALL_GAP  # noqa: E402

NS = (8, 16, 32, 64, 128)
PLAIN = {8: f"{REPO}/outputs/port/evaluate/seq_len_8_test/20260922_151900_156676/20260922_151917_faithful/eval.csv",
         16: f"{REPO}/outputs/diag/eval/grid/N16/20260922_153655_faithful/eval.csv",
         32: f"{REPO}/outputs/diag/eval/grid/N32/20260922_154242_faithful/eval.csv",
         64: f"{REPO}/outputs/diag/eval/grid/N64/20260922_163642_faithful/eval.csv",
         128: f"{REPO}/outputs/diag/eval/grid/N128/20260922_163729_faithful/eval.csv"}
UNIT_TABLE = {8: f"{REPO}/outputs/scaleup/mmred/qwen2.5-vl-7b/s1u_unit/TABLE_seq8.csv",
              16: f"{REPO}/outputs/scaleup/mmred/qwen2.5-vl-7b/s1u_unit/TABLE_seq16.csv"}
S4 = f"{REPO}/outputs/scaleup/mmred/qwen2.5-vl-7b/s4_method"
ARMS = {"O": "twopass_oracle", "G": "twopass_L20seq16"}
CLASS_ORDER = ("N-wall", "no wall", "perception", "k-wall", "text", "mixed")
# the seven types whose evidence set is one frame at every N (k = 1 in the oracle n_read table)
FIXED_K1 = ("char_at_frame", "room_at_frame", "n_char_at_frame", "char_on_char_at_frame", "n_empty", "first_app", "final_app")
# the five types whose evidence set is the whole video (k = N): the two-pass reads every frame, O = P by construction
WHOLE = ("room_empty", "rooms_visited", "spend_alone", "spend_together", "where_spend")

Rows = List[dict]


def read_rows(path: str) -> Rows:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def is_exact(row: dict) -> bool:
    return row.get("gate_fp", "") == "0" and row.get("gate_fn", "") == "0"


def per_type_acc(rows: Rows, evidence_only: bool = False) -> Dict[str, Tuple[float, int]]:
    """Accuracy per type; evidence_only drops rows read with zero frames (empty evidence set), as the unit table's E does."""
    by: Dict[str, List[int]] = defaultdict(list)
    for r in rows:
        if evidence_only and r.get("n_read", "") != "" and int(r["n_read"]) == 0:
            continue
        by[r["qtype"]].append(int(r["correct"]))
    return {q: (sum(v) / len(v), len(v)) for q, v in by.items()}


def per_type_mean(rows: Rows, col: str) -> Dict[str, float]:
    by: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        if r.get(col, "") != "":
            by[r["qtype"]].append(float(r[col]))
    return {q: sum(v) / len(v) for q, v in by.items()}


def overall_acc(rows: Rows) -> float:
    return sum(int(r["correct"]) for r in rows) / len(rows)


def latest_eval(pattern: str) -> Optional[str]:
    hits = sorted(p for p in glob.glob(pattern) if os.path.getsize(p) > 0)
    return hits[-1] if hits else None


def unit_e(path: str) -> Dict[str, float]:
    out = {}
    for r in read_rows(path):
        if r.get("E frame hi", "") != "":
            out[r["task"]] = float(r["E frame hi"])
    return out


def f(x: Optional[float]) -> str:
    return "—" if x is None else f"{x:.2f}"


def load_two_pass() -> Dict[str, Dict[int, Rows]]:
    rows_by: Dict[str, Dict[int, Rows]] = {arm: {} for arm in ARMS}
    for arm, sub in ARMS.items():
        for N in NS:
            p = latest_eval(f"{S4}/seq_len_{N}_test/{sub}/2*/eval.csv")
            if p:
                rows_by[arm][N] = read_rows(p)
    return rows_by


def ladder_lines(plain: Dict[int, Dict[str, Tuple[float, int]]], E8: Dict[str, float], E16: Dict[str, float],
                 rows_by: Dict[str, Dict[int, Rows]]) -> List[str]:
    """The per-type ladder table and the pooled-by-class table."""
    two = {"O": {N: per_type_acc(r, evidence_only=True) for N, r in rows_by["O"].items()},
           "G": {N: per_type_acc(r) for N, r in rows_by["G"].items()}}
    tasks = {t.name: t for t in MMRED}
    lines = []
    hdr = ("| type | class | T | E8 | E16 | " + " | ".join(f"P{N}" for N in NS) + " | cross N | "
           + " | ".join(f"O{N}" for N in NS) + " | " + " | ".join(f"G{N}" for N in NS) + " |")
    lines.append(hdr)
    lines.append("|" + "---|" * (hdr.count("|") - 1))
    pooled: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for name in sorted(tasks):
        t = tasks[name]
        cls = CLASS_SHORT[classify(t)]
        P = {N: plain[N].get(name, (None, 0))[0] for N in NS if N in plain}
        e8 = E8.get(name)
        cross = "—"
        if not t.whole and e8 is not None:
            for N in NS:
                if P.get(N) is not None and gap(e8, P[N]) >= NWALL_GAP:
                    cross = str(N)
                    break
        O = {N: two["O"].get(N, {}).get(name, (None, 0))[0] for N in NS}
        G = {N: two["G"].get(N, {}).get(name, (None, 0))[0] for N in NS}
        lines.append(f"| {name} | {cls} | {f(t.T)} | {f(e8)} | {f(E16.get(name))} | " + " | ".join(f(P.get(N)) for N in NS)
                     + f" | {cross} | " + " | ".join(f(O[N]) for N in NS) + " | " + " | ".join(f(G[N]) for N in NS) + " |")
        for N in NS:
            for tag, val in (("P", P.get(N)), ("O", O[N]), ("G", G[N])):
                if val is not None:
                    pooled[cls][f"{tag}{N}"].append(val)
        if e8 is not None:
            pooled[cls]["E8"].append(e8)
    lines.append("\n## Pooled by class (mean of per-type accuracies)\n")
    cols = ["E8"] + [f"P{N}" for N in NS] + [f"O{N}" for N in NS] + [f"G{N}" for N in NS]
    lines.append("| class | n types | " + " | ".join(cols) + " |")
    lines.append("|" + "---|" * (len(cols) + 2))
    for cls in CLASS_ORDER:
        if cls not in pooled:
            continue
        n = len(pooled[cls]["P8"])
        lines.append(f"| {cls} | {n} | " + " | ".join(f(sum(v) / len(v)) if (v := pooled[cls].get(c)) else "—" for c in cols) + " |")
    return lines


def overall_lines(plain_rows: Dict[int, Rows], rows_by: Dict[str, Dict[int, Rows]]) -> List[str]:
    """Overall accuracy per N (all 1200 rows) for P, O, G, and O − P / G − P / O − G."""
    lines = ["\n## Overall (all 24 types, 1200 rows per N)\n", "| N | P | O | G | O − P | G − P | O − G |", "|---|---|---|---|---|---|---|"]
    for N in NS:
        P = overall_acc(plain_rows[N]) if N in plain_rows else None
        O = overall_acc(rows_by["O"][N]) if N in rows_by["O"] else None
        G = overall_acc(rows_by["G"][N]) if N in rows_by["G"] else None
        d = lambda a, b: None if a is None or b is None else a - b  # noqa: E731
        lines.append(f"| {N} | {f(P)} | {f(O)} | {f(G)} | {f(d(O, P))} | {f(d(G, P))} | {f(d(O, G))} |")
    return lines


def k_lines(rows_by: Dict[str, Dict[int, Rows]]) -> List[str]:
    kmean = {N: per_type_mean(r, "n_read") for N, r in rows_by["O"].items()}
    if not kmean:
        return []
    lines = ["\n## Frames read by the oracle two-pass (mean n_read per type; k grows with N where the type is not fixed-k)\n",
             "| type | " + " | ".join(f"k@{N}" for N in NS) + " |", "|" + "---|" * (len(NS) + 1)]
    for t in sorted(x.name for x in MMRED):
        lines.append(f"| {t} | " + " | ".join(f"{kmean[N][t]:.1f}" if N in kmean and t in kmean[N] else "—" for N in NS) + " |")
    return lines


def decomposition_lines(rows_by: Dict[str, Dict[int, Rows]]) -> List[str]:
    """Gate loss split: rows whose kept set equals the oracle's (exact) vs the rest; agreement of G with O on exact rows."""
    lines = ["\n## Gate decomposition (G vs O, same rows)\n",
             "exact = gate_fp = gate_fn = 0 (the gate kept exactly the labelled evidence). On exact rows the packed read sees the "
             "same frames as the oracle, so G = O there is the check that the loss is in the kept set, not in the read.\n",
             "| N | exact rows | same answer as O on exact | acc G = O on exact | G on inexact | O on inexact | O − G overall | (1 − exact) × (O − G on inexact) |",
             "|---|---|---|---|---|---|---|---|"]
    for N in NS:
        if N not in rows_by["G"] or N not in rows_by["O"]:
            continue
        O = {r["qid"]: r for r in rows_by["O"][N]}
        G = rows_by["G"][N]
        exact = [r for r in G if is_exact(r)]
        inexact = [r for r in G if not is_exact(r)]
        same = sum(r["pred"] == O[r["qid"]]["pred"] for r in exact)
        acc_exact = overall_acc(exact) if exact else float("nan")
        g_in = overall_acc(inexact) if inexact else float("nan")
        o_in = sum(int(O[r["qid"]]["correct"]) for r in inexact) / len(inexact) if inexact else float("nan")
        loss = overall_acc(rows_by["O"][N]) - overall_acc(G)
        lines.append(f"| {N} | {len(exact)}/{len(G)} = {len(exact) / len(G):.3f} | {same}/{len(exact)} | {acc_exact:.3f} | {g_in:.3f} ({len(inexact)}) | "
                     f"{o_in:.3f} | {loss:.3f} | {(len(inexact) / len(G)) * (o_in - g_in):.3f} |")
    return lines


def gate_type_lines(rows_by: Dict[str, Dict[int, Rows]]) -> List[str]:
    """Per type and N: oracle k, gate kept, exact-set rate, mean gate_fp, mean gate_fn, zero-kept rows, G on exact / inexact rows."""
    lines = ["\n## Gate per type (k = oracle frames, kept = gate frames, fp/fn per row, zero = rows where the gate kept nothing)\n"]
    for N in NS:
        if N not in rows_by["G"] or N not in rows_by["O"]:
            continue
        k_of = per_type_mean(rows_by["O"][N], "n_read")
        by: Dict[str, Rows] = defaultdict(list)
        for r in rows_by["G"][N]:
            by[r["qtype"]].append(r)
        lines.append(f"\n### N = {N}\n")
        lines.append("| type | k | kept | exact | fp | fn | zero | G | G on exact (n) | G on inexact (n) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for t in sorted(by):
            rows = by[t]
            exact = [r for r in rows if is_exact(r)]
            inexact = [r for r in rows if not is_exact(r)]
            n = len(rows)
            kept = sum(int(r["n_evid"]) for r in rows) / n
            fp = sum(int(r["gate_fp"]) for r in rows) / n
            fn = sum(int(r["gate_fn"]) for r in rows) / n
            zero = sum(int(r["n_evid"]) == 0 for r in rows)
            g_ex = f"{overall_acc(exact):.2f} ({len(exact)})" if exact else "— (0)"
            g_in = f"{overall_acc(inexact):.2f} ({len(inexact)})" if inexact else "— (0)"
            lines.append(f"| {t} | {k_of.get(t, float('nan')):.1f} | {kept:.1f} | {len(exact) / n:.2f} | {fp:.2f} | {fn:.2f} | {zero} | "
                         f"{overall_acc(rows):.2f} | {g_ex} | {g_in} |")
    return lines


def header_lines() -> List[str]:
    return ["# MMReD ladder — plain P, evidence-only E, two-pass oracle O and gated G per type and N "
            "(Qwen2.5-VL-7B, official test, 50 rows per type per N)\n",
            "class = the page's pre-registered rule at N=8 (text / k-wall / perception / N-wall / no wall). cross N = first N with "
            "E8 − P(N) ≥ 0.10 (fixed-k types). O = two-pass behind the oracle labels (fenced question-first scan, packed re-read of "
            "the labelled frames in the paper layout; rows with n_read > 0, as E). G = the same two-pass behind the L20 gate fitted "
            "on the seq16 train capture (gate_L20_seq16train.npz, logit > 0). Prediction (2026-10-17, before the two-pass runs): "
            "O(N) = E8 within noise for every fixed-k type at every N; O(N) = P(N) for the five whole-video types; G(N) ≤ O(N) with "
            "the loss on the index-referenced types (*_at_frame, n_empty) coming from kept false frames (gate_fp) and elsewhere "
            "from missed frames (gate_fn).\n",
            f"fixed k = 1 types: {', '.join(FIXED_K1)}. whole-video types (k = N): {', '.join(WHOLE)}. "
            "The other twelve types have evidence sets that grow with N (see the n_read table).\n"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    plain_rows = {N: read_rows(p) for N, p in PLAIN.items() if os.path.exists(p)}
    plain = {N: per_type_acc(r) for N, r in plain_rows.items()}
    E8, E16 = unit_e(UNIT_TABLE[8]), unit_e(UNIT_TABLE[16])
    rows_by = load_two_pass()
    lines = header_lines()
    lines += ladder_lines(plain, E8, E16, rows_by)
    lines += overall_lines(plain_rows, rows_by)
    lines += k_lines(rows_by)
    lines += decomposition_lines(rows_by)
    lines += gate_type_lines(rows_by)
    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
