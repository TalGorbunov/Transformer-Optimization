#!/usr/bin/env python3
"""Group folds for held-out gates (CPU, seconds; MECHANISM cell C1): which groups may each fold's gate train on.

The groups of a gate_capture.py run (video ids on real video, qids on MMReD) are sorted, shuffled with --seed and
dealt into --folds folds, the rule of gate_fit.py --folds. For fold f this writes

  <output>/fold<f>_train_groups.txt    every group that is NOT in fold f, one per line

which gate_fit.py --save-gate <output>/fold<f>.npz --train-groups-file <that file> fits a gate on, and which
select_frames.py gate --folds-dir <output> reads to find a row's gate: the fold whose training groups do not hold
the row's group. Every group is held out by exactly one fold.

Anchors: none (new 2026-12); pinned by tests/test_select_frames.py.
Usage:
  python experiments/gate_folds.py --capture outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/native_mp151200/\\
planted_N16/fenced_qfirst/20261011_100157_175646 --folds 5 --seed 0 --output outputs/mechanism/c1/gates/vnbench/seed0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Sequence

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from experiments._gate_common import CAPTURE_FILE, single_run_dir  # noqa: E402

TRAIN_GROUPS_NAME = "fold{fold}_train_groups.txt"      # select_frames.py reads the same names
GATE_NAME = "fold{fold}.npz"


def deal_folds(groups: Sequence[str], folds: int, seed: int) -> List[List[str]]:
    """The groups of each fold: unique groups in sorted order, shuffled by RandomState(seed), group i -> fold i % folds
    (gate_fit.py's --folds rule, so a fold here is a fold there)."""
    unique = np.unique(np.asarray(groups))
    np.random.RandomState(seed).shuffle(unique)
    dealt: List[List[str]] = [[] for _ in range(folds)]
    for index, group in enumerate(unique.tolist()):
        dealt[index % folds].append(str(group))
    return dealt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--capture", type=Path, required=True, help="the gate_capture run the gates are fitted on")
    parser.add_argument("--folds", type=int, default=5, help="number of folds")
    parser.add_argument("--seed", type=int, default=0, help="seed of the group shuffle")
    parser.add_argument("--output", type=Path, required=True, help="directory for the fold files (must hold none)")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    capture_path = single_run_dir(args.capture, CAPTURE_FILE) / CAPTURE_FILE
    existing = sorted(args.output.glob("fold*")) if args.output.is_dir() else []
    if existing:
        raise SystemExit(f"{args.output} already holds fold files ({existing[0].name}, ...); choose a new directory")
    groups = np.load(capture_path, allow_pickle=False)["group"]
    dealt = deal_folds(groups.tolist(), args.folds, args.seed)
    if min(len(fold) for fold in dealt) == 0:
        raise SystemExit(f"{capture_path}: {len(set(groups.tolist()))} groups cannot fill {args.folds} folds")
    args.output.mkdir(parents=True, exist_ok=True)
    for fold in range(args.folds):
        train = sorted(group for other in range(args.folds) if other != fold for group in dealt[other])
        header = (f"# groups fold {fold} of {args.folds} may train on (seed {args.seed}); held out: {len(dealt[fold])}"
                  f" groups; capture {capture_path}\n")
        (args.output / TRAIN_GROUPS_NAME.format(fold=fold)).write_text(header + "\n".join(train) + "\n")
        print(f"fold {fold}: trains on {len(train)} groups, holds out {len(dealt[fold])}")
    print("wrote", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
