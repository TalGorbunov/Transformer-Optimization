"""CPU tests for core.metrics. Run: python tests/test_metrics.py"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.metrics import bootstrap_ci, split_by_answer


ROWS = [{"qtype": "steps_in_room", "answer": "3"}, {"qtype": "steps_in_room", "answer": "20"},
        {"qtype": "first_app", "answer": "Kitchen"}, {"qtype": "first_app", "answer": "Garden"}]
PREDS = ["3", "16", "Kitchen", None]


def test_split_by_answer():
    s = split_by_answer(ROWS, PREDS, threshold=16)
    assert s["<=16"] == (1.0, 1) and s[">16"] == (0.0, 1)     # only numeric qtypes counted


def test_bootstrap_ci():
    lo, hi = bootstrap_ci([True] * 30)
    assert lo == hi == 1.0
    lo, hi = bootstrap_ci([True] * 60 + [False] * 40, seed=1)
    assert lo < 0.6 < hi and hi - lo < 0.25


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name); fn()
    print("ALL OK")
