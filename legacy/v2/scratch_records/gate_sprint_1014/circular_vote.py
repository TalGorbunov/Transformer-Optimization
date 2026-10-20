#!/usr/bin/env python3
"""How much of the circular loss is option-order sensitivity? (sprint analysis, 2026-10-15)

A vnbench4 run answers each video under four option orders (qid <stem>, <stem>_t1, _t2, _t3). The circular rule
counts a video only if all four letters are right. This script maps every try's predicted letter back to the option
TEXT (data/vnbench_4try/json/test.json) and takes the majority text over the four tries: "vote accuracy" is the share
of videos whose voted text is the gold text. It is an analysis of order sensitivity, not a readout the method claims
(the vote is outside the model). Several eval.csv files are pooled (e.g. the two folds).
Usage: python circular_vote.py --eval A/eval.csv B/eval.csv --out X.md
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

FAMILIES = {"retrieval": ("ret_edit1", "ret_insert1", "ret_insert2"), "ordering": ("ord_edit1", "ord_insert1", "ord_insert2"),
            "counting": ("cnt_edit1", "cnt_insert1", "cnt_edit2")}
TRY = re.compile(r"^(.*)_t([123])$")


def option_texts(rows: List[dict]) -> Dict[str, Tuple[List[str], str]]:
    """qid -> (choice texts without their letter, gold text)."""
    out = {}
    for r in rows:
        texts = [c.split(". ", 1)[1] if ". " in c else c for c in r["choices"]]
        out[r["qid"]] = (texts, texts[int(r["answer_index"])])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", nargs="+", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=Path("data/vnbench_4try/json/test.json"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    choices = option_texts(json.loads(args.json.read_text()))
    by_video: Dict[str, Dict[int, Tuple[str, bool]]] = defaultdict(dict)     # stem -> try -> (predicted text, correct)
    task_of: Dict[str, str] = {}
    for path in args.eval:
        with path.open(newline="") as fh:
            for r in csv.DictReader(fh):
                m = TRY.match(r["qid"])
                stem, t = (m.group(1), int(m.group(2))) if m else (r["qid"], 0)
                texts, gold = choices[r["qid"]]
                letter = r["pred"].strip()[:1].upper()
                predicted = texts["ABCD".index(letter)] if letter in "ABCD" and "ABCD".index(letter) < len(texts) else ""
                by_video[stem][t] = (predicted, bool(int(r["correct"])))
                task_of[stem] = r["qtype"]
    stats: Dict[str, List[Tuple[bool, bool, bool]]] = defaultdict(list)     # task -> (circular, vote, try0)
    for stem, tries in by_video.items():
        if len(tries) != 4:
            continue
        circular = all(c for _, c in tries.values())
        votes = Counter(p for p, _ in tries.values() if p)
        gold = choices[stem][1]
        top_text, top_n = votes.most_common(1)[0] if votes else ("", 0)
        unanimous_runner = len(votes) > 1 and votes.most_common(2)[1][1] == top_n
        vote = (top_text == gold) and not unanimous_runner
        stats[task_of[stem]].append((circular, vote, tries[0][1]))
    lines = ["# Circular score vs majority vote over the four option orders", "",
             f"files: {', '.join(str(p) for p in args.eval)}", "",
             "| task | videos | circular | vote | try 0 | order-sensitive videos (vote right, circular wrong) |", "|---|---|---|---|---|---|"]
    fam_rows: Dict[str, List[float]] = defaultdict(list)
    for task in sorted(stats):
        s = stats[task]
        n = len(s)
        circ, vote, t0 = (sum(x[i] for x in s) / n for i in range(3))
        sensitive = sum(1 for x in s if x[1] and not x[0])
        lines.append(f"| {task} | {n} | {circ:.3f} | {vote:.3f} | {t0:.3f} | {sensitive} |")
        for fam, tasks in FAMILIES.items():
            if task in tasks:
                fam_rows[fam].append((circ, vote, t0))
    overall = []
    for fam, vals in fam_rows.items():
        m = [sum(v[i] for v in vals) / len(vals) for i in range(3)]
        overall.append(m)
        lines.append(f"| **{fam}** | | **{m[0]:.3f}** | **{m[1]:.3f}** | {m[2]:.3f} | |")
    if overall:
        o = [sum(m[i] for m in overall) / len(overall) for i in range(3)]
        lines.append(f"| **overall** | | **{o[0]:.3f}** | **{o[1]:.3f}** | {o[2]:.3f} | |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-5:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
