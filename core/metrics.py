"""Dataset-neutral scoring helpers: bootstrap intervals. Exact match is core.prompt.exact_match (per dataset:
DatasetSpec.match); MMReD's numeric answer-coverage split is core.data.mmred.split_by_answer.

Twin: legacy/v1/gnnformer/metrics.py (the carrier-era d′ estimator and √N law live only there and in
legacy/v2/core/metrics.py). tests/test_metrics.py pins bootstrap_ci on toy data.
"""
from __future__ import annotations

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
