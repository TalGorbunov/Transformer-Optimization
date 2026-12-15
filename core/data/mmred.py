"""The official MMReD benchmark as a DatasetSpec: a thin adapter over core.mmred and
core.prompt (nothing moves; those modules keep their tests). Rows become Samples whose
frame paths are the official renders (`images/<config>_<split>/<qid>/frame_%04d.png`),
whose evidence is core.mmred.evidence_frames, and whose group is the qid.

Pinned by tests/test_data.py: same qids and order as load_split, evidence == evidence_frames,
verify() == gold parity on the real seq_len_8 test split, parse/match == core.prompt.
The diagnostics' view (answer_prefix, answer_labels, stratum, flip_pair; restructure step R11): the answer row is
reached by teacher-forcing core.prompt.ANSWER_PREFIX, and a flip pair is core.data.mmred_flips' edit of the row,
re-rendered.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..constants import CHARS, NOBODY, ROOMS, SEQ_LENS
from ..mmred import NUMERIC_QTYPES, QTYPES, evidence_frames, load_split, recompute_answer, states
from ..prompt import ANSWER_CLOSING, ANSWER_PREFIX, SYSTEM_PROMPT, answer_target, exact_match, parse_answer
from .base import AnswerForm, DatasetSpec, FlipPair, Sample, evidence_strata
from .mmred_flips import answer_labels, flip_pair_of

MAX_ANSWER_DIGITS = 3                      # a count is at most the sequence length, and SEQ_LENS stop at 128
# The official inference's guided_json schema per answer type (upstream scripts/openai_server_inference.py:
# RoomAnswer | NumberAnswer | PersonAnswer), keyed by the row's `atype` as there.
ANSWER_FORMS = {
    "room": AnswerForm(choices=tuple(ROOMS), closing=ANSWER_CLOSING),
    "number": AnswerForm(max_digits=MAX_ANSWER_DIGITS, closing=ANSWER_CLOSING),
    "person": AnswerForm(choices=(*CHARS, NOBODY), closing=ANSWER_CLOSING),
}


def accuracy_of(flags: Sequence[bool]) -> Tuple[float, int]:
    """(accuracy, rows); nan when there are no rows."""
    count = len(flags)
    return (float(sum(flags)) / count if count else float("nan"), count)


def split_by_answer(rows: Sequence[dict], preds: Sequence[Optional[str]], threshold: int = 16
                    ) -> Dict[str, Tuple[float, int]]:
    """For numeric qtypes: accuracy on answers <= threshold vs > threshold (the coverage split of plan §7.2;
    16 = the largest count in the training lengths). Moved from core.metrics (restructure step R12)."""
    low: List[bool] = []
    high: List[bool] = []
    for row, pred in zip(rows, preds):
        if row["qtype"] not in NUMERIC_QTYPES:
            continue
        gold = str(row["answer"])
        (low if int(gold) <= threshold else high).append(exact_match(pred, gold))
    return {f"<={threshold}": accuracy_of(low), f">{threshold}": accuracy_of(high)}


class MMReD(DatasetSpec):
    name = "mmred"
    default_root = "data/mmred_hf"
    qtypes = tuple(QTYPES)
    protocols = ("mmred",)                 # N is a generator config, not a sampling protocol
    system_prompt = SYSTEM_PROMPT
    answer_prefix = ANSWER_PREFIX
    probe_qtypes = ("steps_in_room",)      # the D2 / D3 cell of the diagnostics

    def split_name(self, protocol: str, n_frames: int, split: str) -> str:
        if protocol != "mmred":
            raise ValueError(f"mmred has one protocol ('mmred'), got {protocol!r}")
        if int(n_frames) not in SEQ_LENS:
            raise ValueError(f"seq_len {n_frames} is not one of {SEQ_LENS}")
        return f"seq_len_{int(n_frames)}_{split}"

    def resolve_split(self, split: str, *, config: Optional[str] = None, protocol: Optional[str] = None,
                      n_frames: Optional[int] = None, unit: Optional[str] = None) -> str:
        """MMReD's own way to name a split: --config seq_len_<N> (the generator config), not a frame count."""
        if config is None:
            return super().resolve_split(split, protocol=protocol, n_frames=n_frames, unit=unit)
        if n_frames is not None:
            raise ValueError("give --config or --n-frames, not both")
        return f"{config}_{split}"

    def load(self, root: Path, split_name: str, qtypes: Optional[Sequence[str]] = None) -> List[Sample]:
        config, split = split_name.rsplit("_", 1)          # "seq_len_8_test" -> ("seq_len_8", "test")
        return [self.sample(r, Path(root)) for r in load_split(config, split, Path(root), qtypes)]

    @staticmethod
    def sample(row: Dict, root: Path) -> Sample:
        """One published row -> Sample. Frame paths mirror core.mmred.frames (native 512 px)."""
        n = len(row["sequence"])
        base = Path(root) / "images" / row["split_dir"] / str(row["qid"])
        ev = evidence_frames(row["qtype"], row["question"], states(row))
        return Sample(qid=str(row["qid"]), question=row["question"], answer=str(row["answer"]),
                      qtype=row["qtype"], frame_paths=tuple(base / f"frame_{i + 1:04d}.png" for i in range(n)),
                      evidence=None if ev is None else frozenset(ev), group=str(row["qid"]), meta=row)

    def question_text(self, sample: Sample) -> str:
        return sample.question                             # upstream process_row: the bare question

    def answer_target(self, sample: Sample) -> str:
        return answer_target(sample.answer)

    def parse(self, raw: str) -> Optional[str]:
        return parse_answer(raw)

    def match(self, pred: Optional[str], sample: Sample) -> bool:
        return exact_match(pred, sample.answer)

    def stop_decoding(self, text: str) -> bool:
        """Stop at the first '}' after "answer" — the JSON object is complete."""
        return "answer" in text and "}" in text.split("answer", 1)[1]

    def verify(self, sample: Sample) -> bool:
        return recompute_answer(sample.qtype, sample.question, states(sample.meta)) == sample.answer

    def answer_labels(self, sample: Sample) -> List[str]:
        return answer_labels(sample.qtype)

    def answer_form(self, sample: Sample) -> AnswerForm:
        answer_type = sample.meta.get("atype")
        if answer_type not in ANSWER_FORMS:
            raise ValueError(f"mmred: row {sample.qid} has atype {answer_type!r}; expected one of "
                             f"{sorted(ANSWER_FORMS)}")
        return ANSWER_FORMS[answer_type]

    def stratum(self, sample: Sample) -> Optional[int]:
        """A numeric qtype is stratified by its gold (on steps_in_room that is the number of evidence frames);
        the other qtypes have no strata."""
        return int(sample.answer) if sample.qtype in NUMERIC_QTYPES else None

    def flip_pair(self, sample: Sample, root: Path, rng: random.Random, work_dir: Path, *,
                  with_control: bool = True) -> Optional[FlipPair]:
        return flip_pair_of(sample, rng, work_dir, with_control)

    def report_extras(self, samples: Sequence[Sample], preds: Sequence[Optional[str]]
                      ) -> Dict[str, Tuple[float, int]]:
        """The paper protocol's coverage split for numeric qtypes: answer <= 16 vs > 16."""
        rows = [{"qtype": s.qtype, "answer": s.answer} for s in samples]
        out = {f"numeric{k}": v for k, v in split_by_answer(rows, preds, 16).items()}
        out.update(evidence_strata(samples, preds, self.match))       # evidence-only rows: accuracy by k
        return out
