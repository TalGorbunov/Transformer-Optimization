"""Shared pieces of the DIAG instruments (probe_hahn.py, probe_attention.py).

Everything here is eval-only and model-agnostic.

  * answer vocabularies + first-token margins per qtype (digits / rooms / people);
  * one-frame flip pairs for count qtypes (k -> k+1, the legacy protocol) and for needle qtypes
    (char_at_frame: move the asked character at the asked step; n_char_at_frame: change the
    number of companions at the asked step) with an answer-preserving control edit in another frame;
  * block_masses / rank_auc: what the photograph does with one attention row. The row itself comes from
    core.attention.AttentionRows (until 2026-12 from QKCapture + row_attention here: Qwen2.5-VL only, frozen in
    legacy/v3/experiments/_diag_common.py and, as the parity reference, in tests/test_attention.py).

Twins: legacy/v1/scripts/sparse/probe_attn_photo.py (photograph), probe_hahn_gated.py (pairs). The
temperature / log-N scaling knobs of the D3 cells live in legacy/v2/experiments/_diag_common.py.
Hidden-state layer numbers follow the legacy convention (see probe_hahn).
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from core.constants import CHARS, NOBODY, ROOMS
from core.mmred import (NUMERIC_QTYPES, evidence_frames, parse_question, recompute_answer, states,
                        with_char_moved)

ANSWER_PREFIX = '{ "answer": "'      # teacher-forced assistant prefix; the next token is the answer's first token

ROOM_QTYPES = {"first_app", "final_app", "char_on_char_first_app", "char_on_char_final_app", "char_at_frame",
               "room_empty", "where_spend", "crowded_room"}
PERSON_QTYPES = {"first_at_room", "last_at_room", "room_on_char_first_app", "room_on_char_final_app", "room_at_frame",
                 "char_on_char_at_frame", "who_spend", "spend_alone", "spend_together"}
NEEDLE_FLIP_QTYPES = ("char_at_frame", "n_char_at_frame")
COUNT_FLIP_QTYPES = ("steps_in_room",)
FLIP_QTYPES = COUNT_FLIP_QTYPES + NEEDLE_FLIP_QTYPES


# ------------------------------------------------------------------ answer vocabulary + margins

def answer_vocab(qtype: str, tok: Any) -> Tuple[List[str], List[int]]:
    """(labels, first-token ids). Digits are single tokens; the six rooms and the six people
    have pairwise-distinct first tokens (checked 2026-09-22), so a first-token margin identifies
    the answer. Numeric golds >= 10 have no single-token id and get no margin row."""
    if qtype in NUMERIC_QTYPES:
        labels = [str(d) for d in range(10)]
    elif qtype in ROOM_QTYPES:
        labels = list(ROOMS)
    elif qtype in PERSON_QTYPES:
        labels = list(CHARS) + [NOBODY]
    else:
        raise ValueError(qtype)
    ids = [int(tok(lbl, add_special_tokens=False).input_ids[0]) for lbl in labels]
    assert len(set(ids)) == len(ids), f"first tokens collide for {qtype}: {list(zip(labels, ids))}"
    return labels, ids


def gold_index(qtype: str, gold: str, labels: Sequence[str]) -> Optional[int]:
    g = str(gold).strip()
    if qtype in NUMERIC_QTYPES:
        return int(g) if g.isdigit() and int(g) <= 9 else None
    return labels.index(g) if g in labels else None


def margin_of(vocab_logits: np.ndarray, gold_idx: int) -> Tuple[float, int]:
    """logit(gold) - max logit over the other labels; argmax index."""
    other = np.delete(vocab_logits, gold_idx)
    return float(vocab_logits[gold_idx] - other.max()), int(np.argmax(vocab_logits))


# ------------------------------------------------------------------ pairs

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


def build_pair(row: Dict[str, Any], rng: random.Random, max_gold: Optional[int] = None,
               gold_set: Optional[Set[int]] = None) -> Optional[Dict[str, Any]]:
    """Dispatch by qtype; max_gold / gold_set filter count qtypes only (needle golds are labels)."""
    qtype = row["qtype"]
    if qtype in COUNT_FLIP_QTYPES:
        gold = int(row["answer"])
        if gold_set is not None:
            if gold not in gold_set:
                return None
        elif max_gold is not None and gold > max_gold:
            return None
        return build_count_pair(row, rng)
    if qtype in NEEDLE_FLIP_QTYPES:
        return build_needle_pair(row, rng)
    raise ValueError(f"no flip protocol for qtype {qtype!r}; supported: {FLIP_QTYPES}")


# ------------------------------------------------------------------ attention rows

def block_masses(w: torch.Tensor, blocks: Sequence[Tuple[int, int]]) -> torch.Tensor:
    """[H, n_blocks] mass per frame block."""
    return torch.stack([w[:, a:b].sum(-1) for (a, b) in blocks], dim=1)


def rank_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC with tie correction (ties count 0.5)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=np.float64)
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


# ------------------------------------------------------------------ encoding

def encode_prompt(processor: Any, frames: Sequence[Any], question: str, layout: str, prefix_ids: Sequence[int],
                  device: Any) -> Dict[str, Any]:
    """Chat-template encode (core.prompt.build_messages) + the teacher-forced JSON prefix, so the
    last position's next-token logits are the answer's first token."""
    from core.backbones.runtime import move_to_device
    from core.prompt import build_messages

    msgs = build_messages(frames, question, layout=layout)
    enc = dict(processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                             return_tensors="pt"))
    pre = torch.tensor([list(prefix_ids)], dtype=enc["input_ids"].dtype)
    enc["input_ids"] = torch.cat([enc["input_ids"], pre], dim=1)
    enc["attention_mask"] = torch.ones_like(enc["input_ids"])
    return move_to_device(enc, device)
