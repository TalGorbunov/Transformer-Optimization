"""The dataset seam: one Sample shape and one DatasetSpec contract for every benchmark the
method runs on (official MMReD today; HERBench lite_v2 and MINERVA next —
docs/SCALEUP_2026-09-23.md §1.1).

A Sample is what an experiment iterates over: its frames (paths resolved at load time, in
temporal order), question and gold, the per-frame evidence labels at THIS frame count
(None = the dataset does not know), and a `group` key that every held-out split must respect
(the qid on MMReD; the video id on real video, where the questions of one video share frames).

A DatasetSpec is the benchmark itself: split naming, rows -> Samples, the official system
prompt, the official parser and scorer, what an integrity check means there, and the extra
report rows the benchmark's protocol asks for. Experiments never import a dataset module
directly; they go through core.data.get_dataset(name).

Contract pinned by tests/test_data.py on the MMReD adapter (core/data/mmred.py).
"""
from __future__ import annotations

import copy
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from PIL import Image


FLIP_KINDS = ("evid", "needle", "generic", "ablate")
DIGITS = "0123456789"


@dataclass(frozen=True)
class AnswerForm:
    """The closed set of texts a constrained answer may be, after the dataset's answer_prefix: one of `choices`, or
    (no choices) an integer of 1 to `max_digits` digits; then `closing`. core.constrained decodes under one."""
    choices: Tuple[str, ...] = ()
    max_digits: int = 0
    closing: str = ""

    def __post_init__(self) -> None:
        if bool(self.choices) == bool(self.max_digits):
            raise ValueError("an AnswerForm is either a set of choices or an integer of max_digits digits")

    @property
    def alphabet(self) -> FrozenSet[str]:
        """Every character an allowed answer can contain."""
        return frozenset(("".join(self.choices) if self.choices else DIGITS) + self.closing)

    def accepts(self, text: str) -> bool:
        """True when `text` is the beginning of an allowed answer (the empty text is)."""
        if self.choices:
            return any((choice + self.closing).startswith(text) for choice in self.choices)
        n_digits = len(text) - len(text.lstrip(DIGITS))
        rest = text[n_digits:]
        if not rest:
            return n_digits <= self.max_digits
        return 1 <= n_digits <= self.max_digits and self.closing.startswith(rest)

    def complete(self, text: str) -> bool:
        """True when `text` is a whole allowed answer, closing included."""
        if not text.endswith(self.closing):
            return False
        value = text[: len(text) - len(self.closing)]
        if self.choices:
            return value in self.choices
        return 1 <= len(value) <= self.max_digits and all(character in DIGITS for character in value)


@dataclass(frozen=True)
class FlipPair:
    """One sample in three versions that differ in single frames (experiments/probe_hahn.py measures what one
    frame does to the answer row):

      base  the sample as published
      flip  frame `flip_t` changed so that the answer changes (kind evid: a filler frame becomes evidence of a
            count; needle: the one asked frame is edited; generic: any single-frame edit that moves the gold), or
            so that an evidence frame is gone (kind ablate: it is replaced by a filler; the question keeps its
            published answer, which the member no longer shows)
      ctrl  frame `ctrl_t` changed so that the answer stays (ctrl_frames is empty when it was not asked for)

    flip_gold is the answer whose margin is read on the flip member: the new gold, or under ablation the published
    gold (the reading is its margin drop). base_evidence / flip_evidence are each member's oracle gate; None =
    the dataset has no evidence rule for this row (the gated arm skips it)."""
    kind: str
    flip_t: int
    ctrl_t: int
    flip_gold: str
    base_frames: Tuple[Path, ...]
    flip_frames: Tuple[Path, ...]
    ctrl_frames: Tuple[Path, ...]
    base_evidence: Optional[FrozenSet[int]]
    flip_evidence: Optional[FrozenSet[int]]


@dataclass(frozen=True)
class Sample:
    qid: str
    question: str                      # the benchmark's own wording, bare
    answer: str                        # canonical gold: the MMReD value, or an MCQ letter
    qtype: str                         # task family (MMReD qtype / HERBench task / MINERVA skill)
    frame_paths: Tuple[Path, ...]      # temporal order; one image item per path
    evidence: Optional[FrozenSet[int]]  # frame indices that are evidence at this N; None = unknown
    group: str                         # leakage key for held-out splits (qid / video_id)
    meta: Dict[str, Any] = field(default_factory=dict, compare=False)   # the raw row + extras

    @property
    def n_frames(self) -> int:
        return len(self.frame_paths)


class DatasetSpec(ABC):
    """The benchmark contract. Class attributes are data; methods are one-liners in adapters."""

    name: str = ""
    default_root: str = ""                 # data/<...> symlink the loader reads by default
    qtypes: Sequence[str] = ()
    numeric_qtypes: Sequence[str] = ()
    protocols: Sequence[str] = ()          # how a frame count N is realised (MMReD: "mmred")
    has_train: bool = False
    supports_counterfactual: bool = False  # probe_hahn re-renders edited frames: MMReD only
    system_prompt: str = ""
    frame_set: Optional[str] = None        # which stored frames the loader reads; None = the dataset has one set
    answer_prefix: str = ""                # assistant text before the answer's first token ("" = the answer opens
                                           # the turn); the probes teacher-force it to reach the answer row
    probe_qtypes: Sequence[str] = ()       # the diagnostics' default cell; empty = every qtype

    # ---- splits + loading
    @abstractmethod
    def split_name(self, protocol: str, n_frames: int, split: str) -> str:
        """The on-disk split for (protocol, N, split): json/<name>.json + its frame dirs."""

    def resolve_split(self, split: str, *, config: Optional[str] = None, protocol: Optional[str] = None,
                      n_frames: Optional[int] = None, unit: Optional[str] = None) -> str:
        """The split name behind a command line (--config | --protocol/--n-frames | --unit, plus --split).
        Default (every dataset whose N is realised by a frame protocol): --unit names the evidence split when the
        dataset stores evidence units, otherwise --n-frames [--protocol] does. ValueError says what is missing."""
        if unit is not None and "evidence" in self.protocols:
            if config is not None or n_frames is not None or protocol is not None:
                raise ValueError("--unit on a video dataset names the split itself; "
                                 "drop --config/--protocol/--n-frames")
            return self.split_name("evidence", unit, split)
        if config is not None:
            raise ValueError("--config is MMReD's config name; other datasets take --protocol/--n-frames")
        if n_frames is None:
            raise ValueError("one of --config (MMReD) or --n-frames [--protocol] is required")
        return self.split_name(protocol or self.protocols[0], n_frames, split)

    def skips_rows(self, split_name: str) -> bool:
        """True when loading this split may leave out rows of the source file by design (a frame protocol that
        cannot build every row at this N), so a qids file may name rows that are absent. Default: never."""
        return False

    def with_frame_set(self, frame_set: Optional[str]) -> "DatasetSpec":
        """This spec reading another stored frame set: a copy, so the registry's object is never changed.
        None returns the spec itself; a dataset with one frame set refuses."""
        if frame_set is None:
            return self
        if self.frame_set is None:
            raise ValueError(f"{self.name} has one frame set; --frame-set does not apply")
        other = copy.copy(self)
        other.frame_set = frame_set
        return other

    @abstractmethod
    def load(self, root: Path, split_name: str, qtypes: Optional[Sequence[str]] = None) -> List[Sample]:
        """Rows of one split as Samples, in the file's order (callers stratify)."""

    def frames(self, sample: Sample) -> List[Image.Image]:
        """The frames as RGB images, native resolution (no resize code here)."""
        return [Image.open(p).convert("RGB") for p in sample.frame_paths]

    # ---- evidence units (the UNIT baseline, plan 2026-10-06; every dataset: one frame = one unit)
    def evidence_only(self, sample: Sample) -> Optional[Sample]:
        """The sample reduced to its evidence frames, in order (the E regime at unit "frame");
        None when the labels are unknown or empty. meta gains protocol="evidence", unit, k, m_eff,
        unit_of_frame, as the video loader's evidence protocol records them."""
        if not sample.evidence:
            return None
        keep = sorted(sample.evidence)
        return replace(sample, frame_paths=tuple(sample.frame_paths[i] for i in keep),
                       evidence=frozenset(range(len(keep))),
                       meta={**sample.meta, "protocol": "evidence", "unit": "frame", "unit_eff": "frame",
                             "k": len(keep), "m_eff": 1.0, "unit_of_frame": list(range(len(keep))),
                             "n_frames": len(keep)})

    def units(self, root: Path, sample: Sample, unit: str = "frame") -> List[Dict[str, Any]]:
        """Per-unit records for the per-unit detection regime (D): one record per frame of the
        sample, kind "pos" when it is evidence, else "neg" (the same sequence's other frames).
        Video datasets override this with their stored clip grids and hard / easy negatives."""
        if unit != "frame":
            raise ValueError(f"{self.name}: the only unit is one frame; got {unit!r}")
        if sample.evidence is None:
            return []
        return [{"uid": f"f{t:02d}", "unit": t, "kind": "pos" if t in sample.evidence else "neg", "centre": float(t),
                 "interval": None, "m": 1, "k": len(sample.evidence), "frame_paths": (p,), "times": [float(t)]}
                for t, p in enumerate(sample.frame_paths)]

    def bare_question(self, sample: Sample) -> str:
        """The question as a per-unit judge sees it: the benchmark's words without its answer-format
        instruction (MCQ datasets add the lettered options). Default: the bare question."""
        return sample.question

    # ---- prompt + scoring (the benchmark's official protocol)
    @abstractmethod
    def question_text(self, sample: Sample) -> str:
        """The user text sent with the frames (MMReD: the bare question; MCQ: question + options
        + the benchmark's instruction line)."""

    @abstractmethod
    def answer_target(self, sample: Sample) -> str:
        """The assistant text a read is trained to emit."""

    @abstractmethod
    def parse(self, raw: str) -> Optional[str]:
        """Model output -> canonical prediction, or None (parse failure)."""

    @abstractmethod
    def match(self, pred: Optional[str], sample: Sample) -> bool:
        """The benchmark's correctness rule."""

    def stop_decoding(self, text: str) -> bool:
        """Early-stop rule for cache-free fenced decoding (default: eos only)."""
        return False

    # ---- integrity + bookkeeping
    def verify(self, sample: Sample) -> bool:
        """Integrity check per row (MMReD: recomputed gold == published). Default: nothing to check."""
        return True

    def stratify_key(self, sample: Sample) -> str:
        """Class key for stratified_order (default: the answer)."""
        return sample.answer

    # ---- the diagnostics' view of a row (experiments/probe_attention.py, probe_hahn.py)
    def answer_labels(self, sample: Sample) -> List[str]:
        """The closed set of answers this row can take, each identified by its first token at the answer row
        (the vocabulary a first-token margin is read over)."""
        raise ValueError(f"{self.name}: no closed answer vocabulary for qtype {sample.qtype!r}")

    def answer_form(self, sample: Sample) -> Optional[AnswerForm]:
        """The texts this row's answer may be, for the constrained readout (core.constrained), or None when the
        dataset states none."""
        return None

    def stratum(self, sample: Sample) -> Optional[int]:
        """The row's stratum for a --k-list / --gold-set quota: by default its number of evidence frames
        (None = unlabelled, or the dataset has no strata for this qtype)."""
        return None if sample.evidence is None else len(sample.evidence)

    def flip_pair(self, sample: Sample, root: Path, rng: random.Random, work_dir: Path, *,
                  with_control: bool = True) -> Optional[FlipPair]:
        """The sample as a FlipPair, or None when this row admits no single-frame flip. `rng` chooses the edit;
        frames a dataset has to make (MMReD renders its edited sequences) go under `work_dir`."""
        raise ValueError(f"{self.name} has no flip protocol")

    def report_extras(self, samples: Sequence[Sample], preds: Sequence[Optional[str]]
                      ) -> Dict[str, Tuple[float, int]]:
        """Extra report rows the protocol asks for ({label: (acc, n)}); default none."""
        return {}


K_STRATA: Tuple[Tuple[str, int, int], ...] = (("k=1", 1, 1), ("k=2-4", 2, 4), ("k>=5", 5, 10 ** 9))


def evidence_strata(samples: Sequence[Sample], preds: Sequence[Optional[str]],
                    match: Callable[[Optional[str], Sample], bool]) -> Dict[str, Tuple[float, int]]:
    """Accuracy by the number of evidence units k (meta["k"], set by the evidence protocol /
    evidence_only): k = 1 rows are pure perception, k > 1 rows add the joint read without
    distractors. Empty when no sample carries k. Also the mean effective frames per unit."""
    rows = [(s, p) for s, p in zip(samples, preds) if "k" in s.meta]
    if not rows:
        return {}
    out: Dict[str, Tuple[float, int]] = {}
    for label, lo, hi in K_STRATA:
        sel = [(s, p) for s, p in rows if lo <= int(s.meta["k"]) <= hi]
        if sel:
            out[label] = (sum(match(p, s) for s, p in sel) / len(sel), len(sel))
    m = [float(s.meta.get("m_eff", 1.0)) for s, _ in rows]
    out["mean_m_eff"] = (sum(m) / len(m), len(m))
    fell = [s for s, _ in rows if s.meta.get("unit_eff") != s.meta.get("unit")]
    out["unit_fallback_rows"] = (len(fell) / len(rows), len(rows))
    return out


def stratified_order(samples: Sequence[Sample], seed: int,
                     key: Optional[Callable[[Sample], str]] = None) -> List[Sample]:
    """Class-interleaved shuffle (round-robin over classes), the same algorithm as
    core.mmred.stratified_order so both give the same order for the same rows and seed
    (tests/test_data.py::test_stratified_order_parity). Every loader goes through this:
    HF rows arrive answer-sorted, so a plain head slice is single-class (the K0 trap)."""
    key = key or (lambda s: s.answer)
    rng = random.Random(seed)
    groups: Dict[str, List[Sample]] = {}
    for s in samples:
        groups.setdefault(str(key(s)), []).append(s)
    keys = sorted(groups)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(groups[k])
    out: List[Sample] = []
    while any(groups[k] for k in keys):
        for k in keys:
            if groups[k]:
                out.append(groups[k].pop())
    return out
