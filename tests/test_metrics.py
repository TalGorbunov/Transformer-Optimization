"""CPU tests for core.metrics. Run: python tests/test_metrics.py"""
from __future__ import annotations

import math
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.metrics import bootstrap_ci, wilson


def test_bootstrap_ci():
    lo, hi = bootstrap_ci([True] * 30)
    assert lo == hi == 1.0
    lo, hi = bootstrap_ci([True] * 60 + [False] * 40, seed=1)
    assert lo < 0.6 < hi and hi - lo < 0.25


def test_wilson() -> None:
    """The values of the function's two former copies (legacy/v3/experiments/figs/ladder_fig.py, evk_fig.py)."""
    pinned = {(0, 10): (0.0, -2.7755575615628914e-17, 0.2775401687666166),
              (10, 10): (1.0, 0.7224598312333834, 1.0),
              (50, 100): (0.5, 0.40382982859014716, 0.5961701714098528),
              (618, 1200): (0.515, 0.4867198172606534, 0.5431844492142716),
              (3, 7): (0.42857142857142855, 0.15821692226262685, 0.7495457695909742)}
    for (k, n), expected in pinned.items():
        assert all(math.isclose(got, want, rel_tol=1e-12, abs_tol=1e-15)
                   for got, want in zip(wilson(k, n), expected)), (k, n, wilson(k, n))
    narrow = wilson(3, 7, z=1.0)
    assert math.isclose(narrow[1], 0.2623087779433162, rel_tol=1e-12)
    assert math.isclose(narrow[2], 0.6126912220566838, rel_tol=1e-12)
    assert all(math.isnan(value) for value in wilson(0, 0))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name); fn()
    print("ALL OK")
