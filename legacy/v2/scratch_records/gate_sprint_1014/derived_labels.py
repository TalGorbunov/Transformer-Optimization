#!/usr/bin/env python3
"""Sprint F13 (2026-10-15): the reader-derived label row of the design brief (section 4, week 1; section 7, open item 2).

Labels for the per-frame probe that need no construction timestamps: inside each question, rank the blocks by the model's
own in-scan yes/no log-odds (the judge logits stored by the F10 capture) and mark the top k as evidence, where k is the
cardinality the ANSWER fixes (retrieval 1, ordering 4, counting = the gold option's number). The probe is then fitted on
those labels and tested against the construction labels, 2-fold by haystack, beside the same fit on construction labels.
Also reported: how often the derived set equals the true set, and the answer-cardinality vs true-count agreement per task.
Usage: python derived_labels.py --capture DIR --json data/vnbench/json/test.json --out TABLE.md
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

JUDGE_WORDS = ("Yes", "No", "yes", "no", " Yes", " No")     # gate_capture.py stores the judge logits in this order
TASK_K = {"ret": 1, "ord": 4}                                  # cardinality fixed by the task family; counting reads the answer


def log_odds(J: np.ndarray) -> np.ndarray:
    yes = [i for i, w in enumerate(JUDGE_WORDS) if w.strip().lower() == "yes"]
    no = [i for i, w in enumerate(JUDGE_WORDS) if w.strip().lower() == "no"]

    def lse(a: np.ndarray) -> np.ndarray:
        m = a.max(1, keepdims=True)
        return np.log(np.exp(a - m).sum(1)) + m[:, 0]

    return lse(J[:, yes]) - lse(J[:, no])


def answer_cardinality(rows: List[dict]) -> Dict[str, int]:
    out = {}
    for r in rows:
        family = r["qtype"].split("_")[0]
        if family in TASK_K:
            out[r["qid"]] = TASK_K[family]
        else:
            text = r["choices"][int(r["answer_index"])].split(". ", 1)[-1].strip()
            out[r["qid"]] = int(text) if text.isdigit() else -1
    return out


def derive_labels(qid: np.ndarray, score: np.ndarray, k_of: Dict[str, int]) -> np.ndarray:
    derived = np.zeros(len(qid), dtype=np.int64)
    index_of = defaultdict(list)
    for i, q in enumerate(qid):
        index_of[q].append(i)
    for q, idx in index_of.items():
        k = k_of.get(q, -1)
        if k <= 0:
            continue
        top = sorted(idx, key=lambda i: -score[i])[:k]
        derived[top] = 1
    return derived


def fit_eval(X: np.ndarray, y_train_src: np.ndarray, y_true: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """2-fold by haystack: fit on y_train_src, return decision scores on the held-out fold (tested later against y_true)."""
    scores = np.zeros(len(y_true), dtype=np.float64)
    for train, test in GroupKFold(n_splits=2).split(X, y_true, groups):
        Xtr = X[train].astype(np.float32)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        clf = LogisticRegression(max_iter=3000, C=1.0)
        clf.fit((Xtr - mu) / sd, y_train_src[train])
        scores[test] = clf.decision_function((X[test].astype(np.float32) - mu) / sd)
    return scores


def metrics(score: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    keep = score > 0
    acc = float((keep == (y == 1)).mean())
    recall = float(keep[y == 1].mean()) if (y == 1).any() else float("nan")
    spec = float((~keep[y == 0]).mean()) if (y == 0).any() else float("nan")
    auc = float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else float("nan")
    return acc, auc, recall, spec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=Path("data/vnbench/json/test.json"))
    ap.add_argument("--layers", type=int, nargs="+", default=[20, 12])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    z = np.load(args.capture / "capture.npz", allow_pickle=False)
    qid, group, qtype, y_true = z["qid"], z["group"], z["qtype"], z["is_evid"].astype(np.int64)
    layers = [int(L) for L in z["layers"]]
    k_of = answer_cardinality(json.loads(args.json.read_text()))
    judge = log_odds(z["J"].astype(np.float64))
    y_derived = derive_labels(qid, judge, k_of)
    tasks = sorted(set(qtype.tolist()))
    lines = [f"# Reader-derived labels vs construction labels (sprint F13; capture `{args.capture}`)", "",
             "Derived label = top-k blocks per question by the in-scan judge log-odds, k = the answer's cardinality.", "",
             "## Label agreement (no fit)", "",
             "| task | questions | answer k == true count | per-frame agreement | derived set == true set |", "|---|---|---|---|---|"]
    for t in tasks + ["pooled"]:
        m = np.ones(len(qid), bool) if t == "pooled" else qtype == t
        qs = sorted(set(qid[m].tolist()))
        k_ok = np.mean([k_of.get(q, -1) == int(y_true[qid == q].sum()) for q in qs])
        exact = np.mean([bool((y_derived[qid == q] == y_true[qid == q]).all()) for q in qs])
        lines.append(f"| {t} | {len(qs)} | {k_ok:.3f} | {(y_derived[m] == y_true[m]).mean():.3f} | {exact:.3f} |")
    for L in args.layers:
        if L not in layers:
            continue
        X = z["X"][:, layers.index(L), :]
        s_derived = fit_eval(X, y_derived, y_true, group)
        s_true = fit_eval(X, y_true, y_true, group)
        lines += ["", f"## Probe at L{L}, 2-fold by haystack, tested against construction labels", "",
                  "| task | fit on derived labels: acc / AUC / recall / spec | fit on construction labels: acc / AUC / recall / spec |",
                  "|---|---|---|"]
        for t in tasks + ["pooled"]:
            m = np.ones(len(qid), bool) if t == "pooled" else qtype == t
            a = metrics(s_derived[m], y_true[m])
            b = metrics(s_true[m], y_true[m])
            lines.append(f"| {t} | {a[0]:.3f} / {a[1]:.3f} / {a[2]:.3f} / {a[3]:.3f} | {b[0]:.3f} / {b[1]:.3f} / {b[2]:.3f} / {b[3]:.3f} |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
