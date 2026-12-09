"""CPU tests for experiments/_diag_common.py: the DIAG pair protocols on synthetic states, the
rank AUC, the first-token margin, and the per-block masses of an attention row (the row itself is
core.attention's: tests/test_attention.py)."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from core.constants import ROOMS  # noqa: E402
from core.mmred import recompute_answer  # noqa: E402
from experiments import _diag_common as dc  # noqa: E402


def _row(qtype, question, answer, seq):
    return {"qid": "t", "qtype": qtype, "question": question, "answer": answer,
            "sequence": [{"step_id": i + 1, "rooms": {r: list(rooms.get(r, [])) for r in ROOMS}} for i, rooms in enumerate(seq)]}


def test_count_pair():
    seq = [{"Kitchen": ["Mary"]}, {"Garden": ["Mary"]}, {"Kitchen": ["Mary", "John"]}, {"Office": ["Mary"]}]
    row = _row("steps_in_room", "How many steps did Mary spend in the Kitchen?", "2", seq)
    p = dc.build_pair(row, random.Random(0))
    assert p["flip_kind"] == "evid" and p["gold"] == "2" and p["flip_gold"] == "3"
    assert p["flip_t"] in (1, 3) and p["evid"] == {0, 2}
    assert recompute_answer("steps_in_room", row["question"], p["flip_states"]) == "3"
    assert recompute_answer("steps_in_room", row["question"], p["ctrl_states"]) == "2"
    assert sum(a != b for a, b in zip(p["base_states"], p["flip_states"])) == 1


def test_needle_pairs():
    seq = [{"Kitchen": ["Mary", "John"]}, {"Garden": ["Mary"], "Office": ["John"]}, {"Bedroom": ["Mary", "John", "Sandra"]}]
    row = _row("char_at_frame", "In which room was Mary at step 2?", "Garden", seq)
    p = dc.build_pair(row, random.Random(1))
    assert p["flip_kind"] == "needle" and p["flip_t"] == 1 and p["evid"] == {1}
    assert p["flip_gold"] != "Garden" and recompute_answer("char_at_frame", row["question"], p["flip_states"]) == p["flip_gold"]
    assert recompute_answer("char_at_frame", row["question"], p["ctrl_states"]) == "Garden" and p["ctrl_t"] != 1
    row2 = _row("n_char_at_frame", "How many other characters were in the same room as Mary at step 3?", "2", seq)
    p2 = dc.build_pair(row2, random.Random(2))
    assert p2["flip_t"] == 2 and p2["flip_gold"] in ("1", "3")
    assert recompute_answer("n_char_at_frame", row2["question"], p2["ctrl_states"]) == "2"


def test_rank_auc_and_margin():
    assert dc.rank_auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert abs(dc.rank_auc(np.array([1.0, 2.0]), np.array([1.0, 2.0])) - 0.5) < 1e-9
    m, pred = dc.margin_of(np.array([0.1, 2.0, 0.5]), 1)
    assert abs(m - 1.5) < 1e-9 and pred == 1
    assert dc.gold_index("steps_in_room", "12", [str(d) for d in range(10)]) is None
    assert dc.gold_index("char_at_frame", "Garden", list(ROOMS)) == 2


def test_block_masses() -> None:
    torch.manual_seed(0)
    weights = torch.softmax(torch.randn(2, 6), dim=-1)           # [heads, keys]
    masses = dc.block_masses(weights, [(0, 2), (2, 5)])
    assert masses.shape == (2, 2)
    assert torch.allclose(masses[:, 0], weights[:, 0:2].sum(-1))
    assert torch.allclose(masses[:, 1], weights[:, 2:5].sum(-1))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(name)
    print("ALL OK")
