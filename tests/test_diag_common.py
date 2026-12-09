"""CPU tests for the pieces the two diagnostics share: MMReD's one-frame pair protocols on synthetic states and on
the fixture rows (core/data/mmred_flips.py: count, needle, and the generic pair of every other qtype), and
experiments/_diag_common.py's first-token vocabulary, margin, rank AUC and per-block masses of an attention row
(the row itself is core.attention's: tests/test_attention.py). The specs' side of a pair (rendered members, the
video ablation) is tests/test_flip_pairs.py."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from core.constants import CHARS, NOBODY, ROOMS  # noqa: E402
from core.data import mmred_flips as flips  # noqa: E402
from core.mmred import NUMERIC_QTYPES, QTYPES, evidence_frames, recompute_answer  # noqa: E402
from experiments import _diag_common as dc  # noqa: E402

FIXTURE_ROWS = _REPO / "tests" / "golden" / "fixtures" / "mmred_seq_len_8_test.json"
GENERIC_QTYPES = ("first_app", "rooms_visited", "crowd_count")   # fixture qtypes that take the generic pair
ARGMAX_QTYPE = "who_spend"       # a strict argmax over per-frame counts: one move changes one count by one, which
                                 # can tie the leader but never replace it, so no single-frame flip exists


def _row(qtype, question, answer, seq):
    return {"qid": "t", "qtype": qtype, "question": question, "answer": answer,
            "sequence": [{"step_id": i + 1, "rooms": {r: list(rooms.get(r, [])) for r in ROOMS}} for i, rooms in enumerate(seq)]}


def test_count_pair():
    seq = [{"Kitchen": ["Mary"]}, {"Garden": ["Mary"]}, {"Kitchen": ["Mary", "John"]}, {"Office": ["Mary"]}]
    row = _row("steps_in_room", "How many steps did Mary spend in the Kitchen?", "2", seq)
    p = flips.build_pair(row, random.Random(0))
    assert p["flip_kind"] == "evid" and p["gold"] == "2" and p["flip_gold"] == "3"
    assert p["flip_t"] in (1, 3) and p["evid"] == {0, 2}
    assert recompute_answer("steps_in_room", row["question"], p["flip_states"]) == "3"
    assert recompute_answer("steps_in_room", row["question"], p["ctrl_states"]) == "2"
    assert sum(a != b for a, b in zip(p["base_states"], p["flip_states"])) == 1


def test_needle_pairs():
    seq = [{"Kitchen": ["Mary", "John"]}, {"Garden": ["Mary"], "Office": ["John"]}, {"Bedroom": ["Mary", "John", "Sandra"]}]
    row = _row("char_at_frame", "In which room was Mary at step 2?", "Garden", seq)
    p = flips.build_pair(row, random.Random(1))
    assert p["flip_kind"] == "needle" and p["flip_t"] == 1 and p["evid"] == {1}
    assert p["flip_gold"] != "Garden" and recompute_answer("char_at_frame", row["question"], p["flip_states"]) == p["flip_gold"]
    assert recompute_answer("char_at_frame", row["question"], p["ctrl_states"]) == "Garden" and p["ctrl_t"] != 1
    row2 = _row("n_char_at_frame", "How many other characters were in the same room as Mary at step 3?", "2", seq)
    p2 = flips.build_pair(row2, random.Random(2))
    assert p2["flip_t"] == 2 and p2["flip_gold"] in ("1", "3")
    assert recompute_answer("n_char_at_frame", row2["question"], p2["ctrl_states"]) == "2"


def test_rank_auc_and_margin():
    assert dc.rank_auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert abs(dc.rank_auc(np.array([1.0, 2.0]), np.array([1.0, 2.0])) - 0.5) < 1e-9
    m, pred = dc.margin_of(np.array([0.1, 2.0, 0.5]), 1)
    assert abs(m - 1.5) < 1e-9 and pred == 1
    assert dc.label_index("12", [str(d) for d in range(10)]) is None, "a two-digit count has no label"
    assert dc.label_index("7", [str(d) for d in range(10)]) == 7 and dc.label_index(" 7 ", list("0123456789")) == 7
    assert dc.label_index("Garden", list(ROOMS)) == 2 and dc.label_index("B", ["A", "B", "C"]) == 1


class _FirstLetterTokenizer:
    """A stand-in tokenizer: the first token of a text is its first character's code point."""

    def __call__(self, text, add_special_tokens=False):
        class _Encoded:
            input_ids = [ord(text[0]), 0]
        return _Encoded()


def test_first_token_ids():
    assert dc.first_token_ids(["A", "B", "C"], _FirstLetterTokenizer()) == [65, 66, 67]
    try:
        dc.first_token_ids(["Kitchen", "Karl"], _FirstLetterTokenizer())
        assert False, "labels that share a first token must be refused"
    except AssertionError as exc:
        assert "collide" in str(exc)


def test_answer_labels_cover_every_qtype():
    for qtype in QTYPES:
        labels = flips.answer_labels(qtype)
        if qtype in NUMERIC_QTYPES:
            assert labels == [str(d) for d in range(10)], qtype
        else:
            assert labels in (list(ROOMS), list(CHARS) + [NOBODY]), qtype
    try:
        flips.answer_labels("no_such_qtype")
        assert False
    except ValueError:
        pass


def _changed_frames(a, b):
    return [t for t, (x, y) in enumerate(zip(a, b)) if x != y]


def test_generic_pairs_on_fixture_rows():
    rows = [row for row in json.loads(FIXTURE_ROWS.read_text(encoding="utf-8")) if row["qtype"] in GENERIC_QTYPES]
    assert {row["qtype"] for row in rows} == set(GENERIC_QTYPES)
    built = {qtype: 0 for qtype in GENERIC_QTYPES}
    for row in rows:
        qtype, question = row["qtype"], row["question"]
        pair = flips.build_pair(row, random.Random(0))
        assert pair == flips.build_pair(row, random.Random(0)), "a seed gives one pair"
        if pair is None:
            continue
        built[qtype] += 1
        assert pair["flip_kind"] == "generic" and pair["gold"] == str(row["answer"]) != pair["flip_gold"]
        assert _changed_frames(pair["base_states"], pair["flip_states"]) == [pair["flip_t"]]
        assert _changed_frames(pair["base_states"], pair["ctrl_states"]) == [pair["ctrl_t"]]
        assert recompute_answer(qtype, question, pair["flip_states"]) == pair["flip_gold"]
        assert recompute_answer(qtype, question, pair["ctrl_states"]) == pair["gold"]
        assert flips.is_flip_answer(qtype, pair["flip_gold"], pair["gold"])
        assert pair["evid"] == evidence_frames(qtype, question, pair["base_states"])
        assert flips.flip_evidence(pair) == evidence_frames(qtype, question, pair["flip_states"])
    assert all(count >= 1 for count in built.values()), built


def test_argmax_qtype_has_no_single_move_flip():
    rows = [row for row in json.loads(FIXTURE_ROWS.read_text(encoding="utf-8")) if row["qtype"] == ARGMAX_QTYPE]
    assert rows and all(flips.build_pair(row, random.Random(seed)) is None for row in rows for seed in range(3))


def test_generic_pair_prefers_a_control_in_the_flipped_frame():
    seq = [{"Kitchen": ["Mary"], "Garden": ["John"]}, {"Office": ["Mary"], "Garden": ["John"]},
           {"Office": ["Mary", "John"]}]
    row = _row("first_app", "In which room did Mary first appear?", "Kitchen", seq)
    pair = flips.build_pair(row, random.Random(3))
    assert pair["flip_kind"] == "generic" and pair["flip_t"] == 0, "only Mary's first frame decides first_app"
    assert pair["flip_gold"] in ROOMS and pair["flip_gold"] != "Kitchen"
    assert pair["ctrl_t"] == 0, "John moved in the same frame keeps the answer"
    assert flips.is_flip_answer("first_app", "Garden", "Kitchen")
    assert not flips.is_flip_answer("first_app", "Kitchen", "Kitchen")
    assert not flips.is_flip_answer("first_app", None, "Kitchen")
    assert flips.is_flip_answer("rooms_visited", "12", "3") and not flips.is_flip_answer("who_spend", "Nowhere", "Mary")
    moves = flips.single_moves([{"rooms": {"Kitchen": ["Mary"], "Garden": []}}])
    assert len(moves) == len(ROOMS) - 1 and all(move[:2] == (0, "Mary") and move[2] != "Kitchen" for move in moves)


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
