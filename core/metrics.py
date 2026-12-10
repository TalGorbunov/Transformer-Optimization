"""Dataset-neutral scoring helpers: bootstrap and Wilson intervals. Exact match is core.prompt.exact_match (per
dataset: DatasetSpec.match); MMReD's numeric answer-coverage split is core.data.mmred.split_by_answer.

Twin: legacy/v1/gnnformer/metrics.py (the carrier-era d′ estimator and √N law live only there and in
legacy/v2/core/metrics.py). tests/test_metrics.py pins bootstrap_ci on toy data and wilson on the values of its
two former copies (legacy/v3/experiments/figs/ladder_fig.py, evk_fig.py).
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np


def bootstrap_ci(correct: Sequence[bool], n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """95 % percentile bootstrap interval of the mean."""
    x = np.asarray(list(correct), dtype=np.float64)
    if x.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float, float]:
    """(k / n, low, high): the Wilson score interval of a proportion of k hits in n rows (z = 1.96: 95 %).
    Three NaNs when n == 0. The interval of the figures that plot accuracy with few rows per point."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, centre - half, centre + half
