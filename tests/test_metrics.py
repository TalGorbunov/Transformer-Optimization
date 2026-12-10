"""CPU tests for core.metrics. Run: python tests/test_metrics.py"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.metrics import bootstrap_ci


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
