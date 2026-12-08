#!/usr/bin/env python3
"""The official VNBench score from vnbench4 runs (eval.csv with all four option orders per video).
VideoNIAH evaluation/eval.py: a video is correct iff all four tries are answered correctly; per-task accuracy
over videos; family (retrieval / ordering / counting) = mean of its three subtasks; overall = mean of the
families. The single-try (try 0) accuracy is printed next to it: the number the try-0 cells report.
Several inputs are pooled (the two haystack folds of a two-pass cell cover disjoint videos).

--vote appends the 2026-10-15 sprint analysis: every try's predicted letter is mapped back to the option TEXT
(data/vnbench_4try/json/test.json) and the four tries vote; "vote" is the share of videos whose majority text
is the gold text (a tie counts as wrong). It measures option-order sensitivity; it is not a readout the method
claims, since the vote happens outside the model.

Anchors: outputs/scaleup/vnbench4/qwen2.5-vl-7b/CIRCULAR_N64.md (plain, uniform N=64: 0.556),
CIRCULAR_TWOPASS_N64.md (two-pass fold A + fold B pooled: 0.677), s4_method/.../CIRCULAR_VOTE_*.md (vote).
  python experiments/vnbench_circular.py <run dir | eval.csv> [<run dir | eval.csv> ...] [--out X.md] [--vote]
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
LETTERS = "ABCD"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run dirs (newest eval.csv inside) or eval.csv files; pooled")
    parser.add_argument("--out", type=Path, default=None, help="write the markdown here as well as printing it")
    parser.add_argument("--vote", action="store_true", help="append the majority-vote table over the four option orders")
    parser.add_argument("--json", type=Path, default=Path("data/vnbench_4try/json/test.json"),
                        help="the four-try rows (choices + answer_index), needed by --vote")
    return parser


def resolve_eval(run: Path) -> Path:
    """An eval.csv as given, or the newest eval.csv under a run dir."""
    if run.suffix == ".csv":
        if not run.is_file():
            raise SystemExit(f"no such file: {run}")
        return run
    found = sorted(run.glob("**/eval.csv"))
    if not found:
        raise SystemExit(f"no eval.csv under {run}")
    return found[-1]


def split_qid(qid: str) -> Tuple[str, int]:
    """'<stem>_t2' -> ('<stem>', 2); a bare qid is try 0."""
    match = TRY.match(qid)
    if match:
        return match.group(1), int(match.group(2))
    return qid, 0


def read_tries(paths: List[Path]) -> Tuple[Dict[str, Dict[int, bool]], Dict[str, Dict[int, str]], Dict[str, str]]:
    """Per video stem: try -> correct, try -> predicted letter, and the task name."""
    correct: Dict[str, Dict[int, bool]] = defaultdict(dict)
    letters: Dict[str, Dict[int, str]] = defaultdict(dict)
    task_of: Dict[str, str] = {}
    for path in paths:
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                stem, attempt = split_qid(row["qid"])
                correct[stem][attempt] = bool(int(row["correct"]))
                letters[stem][attempt] = row["pred"].strip()[:1].upper()
                task_of[stem] = row["qtype"]
    return correct, letters, task_of


def circular_lines(paths: List[Path], correct: Dict[str, Dict[int, bool]], task_of: Dict[str, str]) -> List[str]:
    per: Dict[str, Tuple[float, float, int, int]] = {}
    for task in sorted(set(task_of.values())):
        stems = [stem for stem, name in task_of.items() if name == task]
        circular = [len(correct[stem]) == 4 and all(correct[stem].values()) for stem in stems]
        try0 = [correct[stem].get(0, False) for stem in stems]
        incomplete = sum(len(correct[stem]) < 4 for stem in stems)
        per[task] = (sum(circular) / len(stems), sum(try0) / len(stems), len(stems), incomplete)
    source = ", ".join(f"`{path}`" for path in paths)
    lines = [f"# official circular score: {source}", "", "| task | circular (all 4 tries) | try 0 only | videos | incomplete |",
             "|---|---|---|---|---|"]
    lines += [f"| {task} | {circ:.3f} | {acc:.3f} | {count} | {inc} |" for task, (circ, acc, count, inc) in per.items()]
    families: Dict[str, Tuple[float, float]] = {}
    for name, tasks in FAMILIES.items():
        have = [per[task] for task in tasks if task in per]
        if have:
            families[name] = (sum(c for c, *_ in have) / len(have), sum(a for _, a, *_ in have) / len(have))
            lines.append(f"| **{name}** | **{families[name][0]:.3f}** | {families[name][1]:.3f} | | |")
    if families:
        overall_circular = sum(c for c, _ in families.values()) / len(families)
        overall_try0 = sum(a for _, a in families.values()) / len(families)
        lines.append(f"| **overall** | **{overall_circular:.3f}** | {overall_try0:.3f} | | |")
    return lines


def option_texts(rows: List[dict]) -> Dict[str, Tuple[List[str], str]]:
    """qid -> (choice texts without their letter prefix, gold text)."""
    out: Dict[str, Tuple[List[str], str]] = {}
    for row in rows:
        texts = [choice.split(". ", 1)[1] if ". " in choice else choice for choice in row["choices"]]
        out[row["qid"]] = (texts, texts[int(row["answer_index"])])
    return out


def predicted_text(letter: str, texts: List[str]) -> str:
    if letter in LETTERS and LETTERS.index(letter) < len(texts):
        return texts[LETTERS.index(letter)]
    return ""


def vote_lines(paths: List[Path], correct: Dict[str, Dict[int, bool]], letters: Dict[str, Dict[int, str]],
               task_of: Dict[str, str], choices: Dict[str, Tuple[List[str], str]]) -> List[str]:
    stats: Dict[str, List[Tuple[bool, bool, bool]]] = defaultdict(list)     # task -> (circular, vote, try0)
    for stem, tries in correct.items():
        if len(tries) != 4:
            continue
        circular = all(tries.values())
        votes: Counter = Counter()
        for attempt, letter in letters[stem].items():
            qid = stem if attempt == 0 else f"{stem}_t{attempt}"
            text = predicted_text(letter, choices[qid][0])
            if text:
                votes[text] += 1
        gold = choices[stem][1]
        top_text, top_count = votes.most_common(1)[0] if votes else ("", 0)
        tie = len(votes) > 1 and votes.most_common(2)[1][1] == top_count
        stats[task_of[stem]].append((circular, top_text == gold and not tie, tries[0]))
    lines = ["", "## Circular score vs majority vote over the four option orders", "",
             f"files: {', '.join(str(path) for path in paths)}", "",
             "| task | videos | circular | vote | try 0 | order-sensitive videos (vote right, circular wrong) |",
             "|---|---|---|---|---|---|"]
    family_rows: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    for task in sorted(stats):
        rows = stats[task]
        count = len(rows)
        circ, vote, try0 = (sum(row[i] for row in rows) / count for i in range(3))
        sensitive = sum(1 for row in rows if row[1] and not row[0])
        lines.append(f"| {task} | {count} | {circ:.3f} | {vote:.3f} | {try0:.3f} | {sensitive} |")
        for family, tasks in FAMILIES.items():
            if task in tasks:
                family_rows[family].append((circ, vote, try0))
    family_means = []
    for family, values in family_rows.items():
        mean = [sum(value[i] for value in values) / len(values) for i in range(3)]
        family_means.append(mean)
        lines.append(f"| **{family}** | | **{mean[0]:.3f}** | **{mean[1]:.3f}** | {mean[2]:.3f} | |")
    if family_means:
        overall = [sum(mean[i] for mean in family_means) / len(family_means) for i in range(3)]
        lines.append(f"| **overall** | | **{overall[0]:.3f}** | **{overall[1]:.3f}** | {overall[2]:.3f} | |")
    return lines


def main() -> int:
    args = build_parser().parse_args()
    paths = [resolve_eval(run) for run in args.runs]
    correct, letters, task_of = read_tries(paths)
    lines = circular_lines(paths, correct, task_of)
    if args.vote:
        choices = option_texts(json.loads(args.json.read_text()))
        lines += vote_lines(paths, correct, letters, task_of, choices)
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
