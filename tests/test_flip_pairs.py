"""CPU tests for the diagnostics' view of a dataset (restructure step R11): DatasetSpec.answer_prefix /
answer_labels / stratum / probe_qtypes / flip_pair on MMReD and on a VNBench-shaped tree, the probes' item builder
(experiments/_diag_common.probe_item, encode_item) and the stratum quota (experiments/_common.rows_per_stratum).

  * MMReD.flip_pair renders the three members with the official renderer: each differs from the base in exactly its
    one frame; the kinds are evid / needle / generic by qtype; with_control=False renders no control but draws the
    same pair (the rng calls do not depend on it).
  * VideoMCQ.flip_pair is an ablation: one evidence frame gives way to the unused filler nearest in time, the
    control replaces a filler; the replacement is a filler candidate the row does not show; uniform rows refuse.
  * probe_item is the dataset's own prompt + answer row: MMReD = the paper's system turn, the teacher-forced
    '{ "answer": "' prefix and the qtype's vocabulary; video = no system turn, no prefix, the option letters, whose
    first tokens are the ids the letter readout uses.
  * probe_hahn: a member whose edited frame equals the base frame is a NullEdit; run_sample skips such a row on an
    ablation pair (a still passage of the video) and lets it stop the run on a rendered pair.
  * rows_per_stratum reproduces the photograph's two legacy loops (MMReD: recomputed gold, strata on numeric qtypes
    only; video: needle-count strata) and counts what it leaves out.

Run: python tests/test_flip_pairs.py   (the tokenizer parts skip when the Qwen2.5-VL processor is not cached)
"""
from __future__ import annotations

import json
import random
import sys
import tempfile
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO = Path(__file__).resolve().parents[1]
for _path in (str(_REPO), str(_REPO / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import _golden  # noqa: E402
from core.constants import CHARS, NOBODY, ROOMS  # noqa: E402
from core.data import FlipPair, Sample, get_dataset, stratified_order  # noqa: E402
from core.data.videoqa import filler_candidates, planted_margin  # noqa: E402
from core.method import letter_readout  # noqa: E402
from core.mmred import NUMERIC_QTYPES  # noqa: E402
from core.prompt import ANSWER_PREFIX, SYSTEM_PROMPT, answer_target  # noqa: E402
from experiments._common import rows_per_stratum  # noqa: E402
from experiments._diag_common import encode_item, probe_item  # noqa: E402
from experiments.probe_hahn import NullEdit, Tally, assert_pair_identity, run_sample  # noqa: E402

MMRED_SPLIT = "seq_len_8_test"
PLANTED_SPLIT = "planted_N8_test"
KIND_OF_QTYPE = {"steps_in_room": "evid", "char_at_frame": "needle", "n_char_at_frame": "needle",
                 "first_app": "generic", "rooms_visited": "generic", "crowd_count": "generic"}


def changed_frames(a: Any, b: Any) -> List[int]:
    return [index for index, (x, y) in enumerate(zip(a, b)) if x.read_bytes() != y.read_bytes()]


def first_pair(spec: Any, samples: List[Sample], root: Path, work_dir: Path, seed: int = 0,
               with_control: bool = True) -> Optional[FlipPair]:
    """The first sample's pair that exists, drawn as the probe draws it (one rng for the run)."""
    rng = random.Random(seed)
    for sample in samples:
        try:
            pair = spec.flip_pair(sample, root, rng, work_dir, with_control=with_control)
        except AssertionError:
            continue
        if pair is not None:
            return pair
    return None


def test_mmred_spec_view() -> None:
    spec = get_dataset("mmred")
    assert spec.answer_prefix == ANSWER_PREFIX == '{ "answer": "' and answer_target("3") == '{ "answer": "3" }'
    assert spec.probe_qtypes == ("steps_in_room",)
    with tempfile.TemporaryDirectory() as tmp:
        root = _golden.write_mmred_root(Path(tmp) / "mmred")
        samples = spec.load(root, MMRED_SPLIT)
        by_qtype: Dict[str, Sample] = {sample.qtype: sample for sample in samples}
        assert spec.answer_labels(by_qtype["steps_in_room"]) == [str(digit) for digit in range(10)]
        assert spec.answer_labels(by_qtype["first_app"]) == list(ROOMS)
        assert spec.answer_labels(by_qtype["who_spend"]) == list(CHARS) + [NOBODY]
        for sample in samples:
            numeric = sample.qtype in NUMERIC_QTYPES
            assert spec.stratum(sample) == (int(sample.answer) if numeric else None), sample.qid


def test_mmred_flip_pairs_render_one_changed_frame() -> None:
    spec = get_dataset("mmred")
    with tempfile.TemporaryDirectory() as tmp:
        root = _golden.write_mmred_root(Path(tmp) / "mmred")
        samples = spec.load(root, MMRED_SPLIT)
        for qtype, kind in KIND_OF_QTYPE.items():
            rows = stratified_order([sample for sample in samples if sample.qtype == qtype], 0, key=spec.stratify_key)
            pair = first_pair(spec, rows, root, Path(tmp) / "work")
            assert pair is not None and pair.kind == kind, (qtype, pair)
            n_frames = rows[0].n_frames
            assert len(pair.base_frames) == len(pair.flip_frames) == len(pair.ctrl_frames) == n_frames
            assert changed_frames(pair.base_frames, pair.flip_frames) == [pair.flip_t], qtype
            assert changed_frames(pair.base_frames, pair.ctrl_frames) == [pair.ctrl_t], qtype
            assert pair.base_frames[0].parent == Path(tmp) / "work" / "base", "members are rendered under work_dir"
            assert pair.base_evidence is not None and pair.flip_evidence is not None
            if kind == "evid":
                assert pair.flip_evidence == pair.base_evidence | {pair.flip_t} and pair.ctrl_t == pair.flip_t
                assert pair.flip_t not in pair.base_evidence
            if kind == "needle":
                assert pair.flip_evidence == pair.base_evidence == frozenset({pair.flip_t})
            bare = first_pair(spec, rows, root, Path(tmp) / "work_bare", with_control=False)
            assert bare is not None and bare.ctrl_frames == ()
            assert (bare.flip_t, bare.ctrl_t, bare.flip_gold) == (pair.flip_t, pair.ctrl_t, pair.flip_gold), qtype
            assert not (Path(tmp) / "work_bare" / "ctrl").exists()


def test_video_flip_pair_is_an_ablation() -> None:
    spec = get_dataset("vnbench")
    with tempfile.TemporaryDirectory() as tmp:
        root = _golden.write_video_root(Path(tmp) / "vnbench")
        samples = spec.load(root, PLANTED_SPLIT)
        assert samples and all(spec.stratum(sample) == len(sample.evidence) for sample in samples)
        assert spec.answer_prefix == "" and spec.probe_qtypes == ()
        work_dir = Path(tmp) / "work"
        work_dir.mkdir()
        for sample in samples:
            assert spec.answer_labels(sample) == list("ABCD")
            pair = spec.flip_pair(sample, root, random.Random(1), work_dir)
            assert pair is not None and pair.kind == "ablate" and pair.flip_gold == sample.answer
            assert pair.base_frames == sample.frame_paths and pair.base_evidence == sample.evidence
            assert pair.flip_t in sample.evidence and pair.ctrl_t not in sample.evidence
            assert pair.flip_evidence == sample.evidence - {pair.flip_t}
            for member, changed in ((pair.flip_frames, pair.flip_t), (pair.ctrl_frames, pair.ctrl_t)):
                differing = [index for index, (a, b) in enumerate(zip(sample.frame_paths, member)) if a != b]
                assert differing == [changed], sample.qid
                replacement = member[changed]
                assert replacement not in sample.frame_paths and replacement.exists()
                assert replacement.parent == root / "pool_native" / sample.meta["video_id"]
            pool = json.loads((root / "pool_native" / sample.meta["video_id"] / "times.json").read_text())
            evidence_times = json.loads((root / "evidence_native" / sample.qid / "times.json").read_text())["times"]
            margin = planted_margin(float(pool["duration"]), sample.n_frames)
            allowed = {root / "pool_native" / sample.meta["video_id"] / f"frame_{index + 1:04d}.jpg"
                       for index in filler_candidates(pool["times"], evidence_times, margin)}
            assert pair.flip_frames[pair.flip_t] in allowed, "the replacement keeps the planting margin"
            again = spec.flip_pair(sample, root, random.Random(1), work_dir, with_control=False)
            assert again.ctrl_frames == () and (again.flip_t, again.ctrl_t) == (pair.flip_t, pair.ctrl_t)
        assert not any(work_dir.iterdir()), "an ablation makes no frame"
        uniform = spec.load(root, "uniform_N8_test")[0]
        try:
            spec.flip_pair(uniform, root, random.Random(0), work_dir)
            assert False, "a uniform row has no planted fillers to swap"
        except ValueError as exc:
            assert "planted" in str(exc)


class OnePairSpec:
    """A dataset stand-in whose flip_pair returns the pair it was given."""

    def __init__(self, pair: FlipPair) -> None:
        self.pair = pair

    def flip_pair(self, _sample: Sample, _root: Path, _rng: random.Random, _work_dir: Path, *,
                  with_control: bool = True) -> FlipPair:
        return self.pair


def test_null_edit_is_skipped_on_ablation_pairs_only() -> None:
    assert_pair_identity([b"a", b"b"], [b"a", b"c"], 1, "row")
    for other, edited, error in (([b"a", b"b"], 1, NullEdit), ([b"x", b"c"], 1, AssertionError)):
        try:
            assert_pair_identity([b"a", b"b"], other, edited, "row")
            raise RuntimeError("must raise")
        except AssertionError as exc:
            assert type(exc) is error, (other, type(exc))
    spec = get_dataset("vnbench")
    with tempfile.TemporaryDirectory() as tmp:
        root = _golden.write_video_root(Path(tmp) / "vnbench")
        sample = spec.load(root, PLANTED_SPLIT)[0]
        real = spec.flip_pair(sample, root, random.Random(1), Path(tmp))
        still = replace(real, ctrl_frames=real.base_frames)       # the control replaces a frame by itself
        tally = Tally(totals=defaultdict(int), gold_hist=defaultdict(list))
        measured = run_sample(None, OnePairSpec(still), sample, root, random.Random(0), Path(tmp), True, tally)
        assert measured is False and dict(tally.totals) == {"null_edit": 1}, "skipped before any forward"
        try:
            run_sample(None, OnePairSpec(replace(still, kind="generic")), sample, root, random.Random(0), Path(tmp),
                       True, tally)
            raise RuntimeError("a rendered pair with a null edit must stop the run")
        except NullEdit:
            pass


def test_base_spec_has_no_flip_protocol() -> None:
    spec = get_dataset("herbench")
    sample = Sample(qid="q", question="?", answer="A", qtype=spec.qtypes[0], frame_paths=(), evidence=None, group="g",
                    meta={"protocol": "uniform", "choices": ["A. x", "B. y"]})
    assert spec.stratum(sample) is None and spec.answer_labels(sample) == ["A", "B"]
    assert spec.stratum(replace(sample, evidence=frozenset({1, 2}))) == 2


def qwen_tokenizer() -> Any:
    try:
        from transformers import AutoProcessor

        from core.constants import MODEL_ID
        return AutoProcessor.from_pretrained(MODEL_ID, use_fast=False)
    except Exception as exc:
        print(f"  [skip] processor unavailable: {type(exc).__name__}")
        return None


def test_probe_item_is_the_datasets_own_prompt() -> None:
    processor = qwen_tokenizer()
    if processor is None:
        return
    from core.backbones import DEFAULT_BACKBONE, get_backbone

    tokenizer, backbone = processor.tokenizer, get_backbone(DEFAULT_BACKBONE)
    with tempfile.TemporaryDirectory() as tmp:
        mmred, video = get_dataset("mmred"), get_dataset("vnbench")
        sample = mmred.load(_golden.write_mmred_root(Path(tmp) / "mmred"), MMRED_SPLIT, ["steps_in_room"])[0]
        item = probe_item(mmred, sample, tokenizer)
        assert item.system_prompt == SYSTEM_PROMPT and item.question == sample.question and item.gold == sample.answer
        assert item.prefix_ids == tokenizer(ANSWER_PREFIX, add_special_tokens=False).input_ids
        assert item.labels == [str(digit) for digit in range(10)] and item.gold_index == int(sample.answer)
        assert item.vocab_ids == [tokenizer(label, add_special_tokens=False).input_ids[0] for label in item.labels]
        assert len(item.frames) == sample.n_frames and item.evidence == sample.evidence
        assert item.k == len(sample.evidence)
        enc = encode_item(item, backbone, processor, "paper", None)
        tail = enc["input_ids"][0, -len(item.prefix_ids):].tolist()
        assert tail == item.prefix_ids, "the answer row follows the prefix"
        assert enc["attention_mask"].shape == enc["input_ids"].shape
        other_frames = list(reversed(item.frames))
        swapped = encode_item(item, backbone, processor, "paper", None, frames=other_frames)
        assert swapped["input_ids"].tolist() == enc["input_ids"].tolist(), "members share the prompt's tokens"
        assert probe_item(mmred, sample, tokenizer, frames=other_frames).frames is other_frames

        clip = video.load(_golden.write_video_root(Path(tmp) / "vnbench"), PLANTED_SPLIT)[0]
        letters = probe_item(video, clip, tokenizer)
        assert letters.system_prompt is None and letters.prefix_ids == [] and letters.labels == list("ABCD")
        assert letters.question == video.question_text(clip) and letters.gold_index == "ABCD".index(clip.answer)
        readout = letter_readout(tokenizer)
        assert letters.vocab_ids == [readout.ids_by_letter[letter][0] for letter in "ABCD"], "the letter readout's ids"


class StrataSpec:
    """A stand-in dataset for rows_per_stratum: stratum = meta['stratum'], verify = meta['ok']."""

    def stratum(self, sample: Sample) -> Optional[int]:
        return sample.meta.get("stratum")

    def verify(self, sample: Sample) -> bool:
        return sample.meta.get("ok", True)


def strata_rows(specs: List[Dict[str, Any]]) -> List[Sample]:
    return [Sample(qid=f"q{index}", question="?", answer="0", qtype="t", frame_paths=(),
                   evidence=None if meta.get("unlabelled") else frozenset({0}), group="g", meta=meta)
            for index, meta in enumerate(specs)]


def test_rows_per_stratum() -> None:
    spec = StrataSpec()
    rows = strata_rows([{"stratum": 1}, {"stratum": 2}, {"stratum": 1, "ok": False}, {"stratum": 1},
                        {"stratum": 3}, {"stratum": 1}, {"stratum": 2, "unlabelled": True}, {"stratum": 2}])
    skipped: Dict[str, int] = defaultdict(int)
    assert [row.qid for row in rows_per_stratum(rows, spec, None, 3, skipped)] == ["q0", "q1", "q3"]
    assert dict(skipped) == {"gold_mismatch": 1}, "no strata: the first `limit` usable rows"
    skipped = defaultdict(int)
    picked = [row.qid for row in rows_per_stratum(rows, spec, [1, 2], 2, skipped)]
    assert picked == ["q0", "q1", "q3", "q7"], "two rows of stratum 1, two of stratum 2 (q6 has no labels)"
    assert dict(skipped) == {"gold_mismatch": 1, "no_evidence": 1}
    skipped = defaultdict(int)
    assert [row.qid for row in rows_per_stratum(rows, spec, [3], 5, skipped)] == ["q4"], "a quota that cannot fill"
    plain = strata_rows([{}, {}, {"unlabelled": True}, {}])
    skipped = defaultdict(int)
    assert [row.qid for row in rows_per_stratum(plain, spec, [1, 2], 2, skipped)] == ["q0", "q1"]
    assert dict(skipped) == {}, "rows without a stratum ignore --k-list: `limit` rows"
    unlabelled_first = strata_rows([{"unlabelled": True}, {"stratum": 1}])
    skipped = defaultdict(int)
    assert [row.qid for row in rows_per_stratum(unlabelled_first, spec, [1], 1, skipped)] == ["q1"]
    assert dict(skipped) == {"no_evidence": 1}, "an unlabelled video row is counted even under a quota"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("ALL OK")
