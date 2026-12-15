"""Scoring helpers: the numeric answer-coverage split of the MMReD report and bootstrap intervals.
Exact match itself is core.prompt.exact_match (per dataset: DatasetSpec.match).

Twin: legacy/v1/gnnformer/metrics.py (the carrier-era d′ estimator and √N law live only there and in
legacy/v2/core/metrics.py). tests/test_metrics.py pins both functions on toy data.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _acc(flags: Sequence[bool]) -> Tuple[float, int]:
    n = len(flags)
    return (float(sum(flags)) / n if n else float("nan"), n)


def split_by_answer(rows: Sequence[dict], preds: Sequence[Optional[str]], threshold: int = 16
                    ) -> Dict[str, Tuple[float, int]]:
    """For numeric qtypes: accuracy on answers <= threshold vs > threshold (the coverage split
    of plan §7.2; 16 = the largest count in the training lengths)."""
    from .mmred import NUMERIC_QTYPES
    from .prompt import exact_match

    lo: List[bool] = []
    hi: List[bool] = []
    for row, pred in zip(rows, preds):
        if row["qtype"] not in NUMERIC_QTYPES:
            continue
        gold = str(row["answer"])
        (lo if int(gold) <= threshold else hi).append(exact_match(pred, gold))
    return {f"<={threshold}": _acc(lo), f">{threshold}": _acc(hi)}


def bootstrap_ci(correct: Sequence[bool], n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """95 % percentile bootstrap interval of the mean."""
    x = np.asarray(list(correct), dtype=np.float64)
    if x.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))
