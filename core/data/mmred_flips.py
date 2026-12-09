"""One-frame edits of an MMReD row for the flip probe (experiments/probe_hahn.py): the published sequence, a `flip`
member whose single edited frame changes the answer, and a `ctrl` member whose single edited frame keeps it. Every
edit moves one character to another room in one frame (core.mmred.with_char_moved); the members are drawn with
the official renderer.

  count    steps_in_room: the asked character is moved INTO the asked room in one non-evidence frame (gold k ->
           k + 1); the control moves it to a third room in the same frame (gold k).
  needle   char_at_frame / n_char_at_frame: the asked step's frame is edited so the answer changes; the control
           is a comparable edit in another frame.
  generic  every other qtype (new 2026-12): the first single-character move, in a seeded order over all frames,
           characters and rooms, whose recomputed gold is another answer of the qtype's vocabulary; the control is
           a move that keeps the gold, in the same frame when one exists. A qtype whose answer is a strict
           argmax over per-frame counts (who_spend, where_spend, ...) has no such move: one move changes one
           count by one, which can tie the leader but not replace it, so its rows give no pair.

build_count_pair and build_needle_pair moved unchanged from experiments/_diag_common.py (restructure step R11):
the same rng calls in the same order, so a seed's pairs are the pairs the stored runs measured (pinned by
tests/golden/probe/hahn_*/pairs.csv). Tests: tests/test_diag_common.py.
"""
from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..constants import CHARS, NOBODY, ROOMS
from ..mmred import (NUMERIC_QTYPES, as_sequence, evidence_frames, parse_question, recompute_answer, render_sequence,
                     states, with_char_moved)
from .base import FlipPair, Sample

ROOM_QTYPES = {"first_app", "final_app", "char_on_char_first_app", "char_on_char_final_app", "char_at_frame",
               "room_empty", "where_spend", "crowded_room"}
PERSON_QTYPES = {"first_at_room", "last_at_room", "room_on_char_first_app", "room_on_char_final_app", "room_at_frame",
                 "char_on_char_at_frame", "who_spend", "spend_alone", "spend_together"}
NEEDLE_FLIP_QTYPES = ("char_at_frame", "n_char_at_frame")
COUNT_FLIP_QTYPES = ("steps_in_room",)
DIGITS = tuple(str(digit) for digit in range(10))      # numeric answers with a first token of their own

Edit = Tuple[int, str, str]                            # (frame, character, the room it is moved to)


def answer_labels(qtype: str) -> List[str]:
    """The answers a first-token margin is read over: the ten digits, the six rooms, or the six people and
    "Nobody" (pairwise-distinct first tokens, checked 2026-09-22). A numeric gold >= 10 has no label."""
    if qtype in NUMERIC_QTYPES:
        return list(DIGITS)
    if qtype in ROOM_QTYPES:
        return list(ROOMS)
    if qtype in PERSON_QTYPES:
        return list(CHARS) + [NOBODY]
    raise ValueError(f"mmred: no answer vocabulary for qtype {qtype!r}")


def _char_room(st: Dict[str, Any], char: str) -> Optional[str]:
    for r, occ in st["rooms"].items():
        if char in occ:
            return r
    return None


def _count(sts: Sequence[Dict[str, Any]], char: str, room: str) -> int:
    return sum(1 for s in sts if char in s["rooms"].get(room, []))


def build_count_pair(row: Dict[str, Any], rng: random.Random) -> Optional[Dict[str, Any]]:
    """steps_in_room: base gold k; flip member moves the asked character INTO the asked room in
    one non-evidence frame (k+1); control moves it to a third room in the same frame (k).
    Twin: experiments/probe_hahn.py::build_pair (2026-09-21), == legacy probe_hahn_gated.build_pair."""
    qtype, question = row["qtype"], row["question"]
    st = states(row)
    gold = int(row["answer"])
    char, room = parse_question(qtype, question)
    evid = evidence_frames(qtype, question, st)
    if evid is None or len(evid) != gold or recompute_answer(qtype, question, st) != str(gold):
        raise AssertionError(f"evidence/gold mismatch in {row['qid']}")
    cands = [t for t in range(len(st)) if t not in evid]
    if not cands:
        return None
    flip_t = int(rng.choice(cands))
    cur = _char_room(st[flip_t], char)
    ctrl_room = str(rng.choice([r for r in ROOMS if r not in (cur, room)]))
    flip_states = list(st)
    flip_states[flip_t] = with_char_moved(st[flip_t], char, room)
    ctrl_states = list(st)
    ctrl_states[flip_t] = with_char_moved(st[flip_t], char, ctrl_room)
    assert _count(st, char, room) == gold and _count(flip_states, char, room) == gold + 1 \
        and _count(ctrl_states, char, room) == gold, row["qid"]
    return dict(qid=row["qid"], qtype=qtype, question=question, gold=str(gold), flip_gold=str(gold + 1),
                flip_t=flip_t, ctrl_t=flip_t, flip_kind="evid", evid=set(evid),
                base_states=st, flip_states=flip_states, ctrl_states=ctrl_states)


def build_needle_pair(row: Dict[str, Any], rng: random.Random) -> Optional[Dict[str, Any]]:
    """Needle qtypes (k = 1, the asked step X). Flip member edits frame X so the answer changes;
    control member makes a comparable edit in a different frame so the answer is preserved.
    char_at_frame: move the asked character to another room at X (answer = the new room).
    n_char_at_frame: move one other character into (or, if all are there, out of) the asked
    character's room at X (answer +/- 1). Both members differ from base in exactly one frame."""
    qtype, question = row["qtype"], row["question"]
    st = states(row)
    gold = str(row["answer"])
    if recompute_answer(qtype, question, st) != gold:
        raise AssertionError(f"gold mismatch in {row['qid']}")
    char, step = parse_question(qtype, question)[:2]
    X = int(step) - 1
    N = len(st)
    if not (0 <= X < N):
        return None
    base_room = _char_room(st[X], char)
    if base_room is None:
        return None
    flip_states = list(st)
    if qtype == "char_at_frame":
        new_room = str(rng.choice([r for r in ROOMS if r != base_room]))
        flip_states[X] = with_char_moved(st[X], char, new_room)
    elif qtype == "n_char_at_frame":
        others = [c for c in CHARS if c != char]
        outside = [c for c in others if _char_room(st[X], c) != base_room]
        inside = [c for c in others if _char_room(st[X], c) == base_room]
        if outside:
            c2 = str(rng.choice(outside))
            flip_states[X] = with_char_moved(st[X], c2, base_room)
        elif inside:
            c2 = str(rng.choice(inside))
            flip_states[X] = with_char_moved(st[X], c2, str(rng.choice([r for r in ROOMS if r != base_room])))
        else:
            return None
    else:
        raise ValueError(qtype)
    flip_gold = recompute_answer(qtype, question, flip_states)
    if flip_gold is None or str(flip_gold) == gold:
        return None
    # control: the same kind of edit in a frame t' != X where the asked character is visible
    cands = [t for t in range(N) if t != X and _char_room(st[t], char) is not None]
    if not cands:
        return None
    ctrl_t = int(rng.choice(cands))
    cur = _char_room(st[ctrl_t], char)
    ctrl_states = list(st)
    ctrl_states[ctrl_t] = with_char_moved(st[ctrl_t], char, str(rng.choice([r for r in ROOMS if r != cur])))
    if recompute_answer(qtype, question, ctrl_states) != gold:
        return None
    return dict(qid=row["qid"], qtype=qtype, question=question, gold=gold, flip_gold=str(flip_gold),
                flip_t=X, ctrl_t=ctrl_t, flip_kind="needle", evid={X},
                base_states=st, flip_states=flip_states, ctrl_states=ctrl_states)


def single_moves(base_states: Sequence[Dict[str, Any]]) -> List[Edit]:
    """Every move of one visible character to another room in one frame, in (frame, character, room) order."""
    moves: List[Edit] = []
    for frame, state in enumerate(base_states):
        for char in CHARS:
            current = _char_room(state, char)
            if current is None:
                continue
            moves += [(frame, char, room) for room in ROOMS if room != current]
    return moves


def moved(base_states: Sequence[Dict[str, Any]], edit: Edit) -> List[Dict[str, Any]]:
    frame, char, room = edit
    edited = list(base_states)
    edited[frame] = with_char_moved(base_states[frame], char, room)
    return edited


def is_flip_answer(qtype: str, answer: Optional[str], gold: str) -> bool:
    """A gold the flip member may take: another answer of the qtype's vocabulary (any number on a numeric qtype)."""
    if answer is None or answer == gold:
        return False
    return answer.isdigit() if qtype in NUMERIC_QTYPES else answer in answer_labels(qtype)


def build_generic_pair(row: Dict[str, Any], rng: random.Random) -> Optional[Dict[str, Any]]:
    """Any qtype: the flip is the first single-character move, in a shuffled order, whose recomputed gold is another
    answer of the vocabulary; the control is the first move that keeps the gold, searched in the flip's own frame
    before the others (same frame edited, answer unchanged). None when no move flips the answer or none keeps it."""
    qtype, question = row["qtype"], row["question"]
    base_states = states(row)
    gold = str(row["answer"])
    if recompute_answer(qtype, question, base_states) != gold:
        raise AssertionError(f"gold mismatch in {row['qid']}")
    moves = single_moves(base_states)
    rng.shuffle(moves)
    flip_edit, flip_gold = None, None
    for edit in moves:
        answer = recompute_answer(qtype, question, moved(base_states, edit))
        if is_flip_answer(qtype, answer, gold):
            flip_edit, flip_gold = edit, answer
            break
    if flip_edit is None:
        return None
    in_flip_frame = [edit for edit in moves if edit[0] == flip_edit[0] and edit != flip_edit]
    elsewhere = [edit for edit in moves if edit[0] != flip_edit[0]]
    ctrl_edit = next((edit for edit in in_flip_frame + elsewhere
                      if recompute_answer(qtype, question, moved(base_states, edit)) == gold), None)
    if ctrl_edit is None:
        return None
    return dict(qid=row["qid"], qtype=qtype, question=question, gold=gold, flip_gold=str(flip_gold),
                flip_t=flip_edit[0], ctrl_t=ctrl_edit[0], flip_kind="generic",
                evid=evidence_frames(qtype, question, base_states),
                base_states=base_states, flip_states=moved(base_states, flip_edit),
                ctrl_states=moved(base_states, ctrl_edit))


def build_pair(row: Dict[str, Any], rng: random.Random) -> Optional[Dict[str, Any]]:
    """The pair of one published row, by its qtype's protocol (module docstring)."""
    qtype = row["qtype"]
    if qtype in COUNT_FLIP_QTYPES:
        return build_count_pair(row, rng)
    if qtype in NEEDLE_FLIP_QTYPES:
        return build_needle_pair(row, rng)
    return build_generic_pair(row, rng)


def flip_evidence(pair: Dict[str, Any]) -> Optional[Sequence[int]]:
    """The flip member's oracle gate. Count: the base's evidence plus the frame that became evidence. Needle: the
    asked frame, as in the base. Generic: the evidence rule on the edited sequence."""
    if pair["flip_kind"] == "generic":
        return evidence_frames(pair["qtype"], pair["question"], pair["flip_states"])
    return set(pair["evid"]) | {pair["flip_t"]}


def render_member(member_states: Sequence[Dict[str, Any]], out_dir: Path) -> Tuple[Path, ...]:
    """The member drawn by the official renderer into a fresh `out_dir`; its frame files in order."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    return tuple(render_sequence(as_sequence(member_states), out_dir))


def flip_pair_of(sample: Sample, rng: random.Random, work_dir: Path, with_control: bool) -> Optional[FlipPair]:
    """MMReD.flip_pair: build the pair from the published row (sample.meta) and render its members under
    `work_dir` (base/, flip/, and ctrl/ when asked for; each call replaces the previous pair's files)."""
    pair = build_pair(sample.meta, rng)
    if pair is None:
        return None
    base_evidence = pair["evid"]
    flip_gate = flip_evidence(pair)
    return FlipPair(
        kind=pair["flip_kind"], flip_t=int(pair["flip_t"]), ctrl_t=int(pair["ctrl_t"]), flip_gold=pair["flip_gold"],
        base_frames=render_member(pair["base_states"], work_dir / "base"),
        flip_frames=render_member(pair["flip_states"], work_dir / "flip"),
        ctrl_frames=render_member(pair["ctrl_states"], work_dir / "ctrl") if with_control else (),
        base_evidence=None if base_evidence is None else frozenset(base_evidence),
        flip_evidence=None if flip_gate is None else frozenset(flip_gate))
