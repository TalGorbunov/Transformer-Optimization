"""CPU tests for experiments/_common.py, the harness evaluate.py, gate_capture.py and probe_attention.py share
(restructure step R6): the flags resolve to the same split, rows and run dir as the blocks each script used to carry.

  * resolve_data: --config / --n-frames / --unit name the split through the dataset spec; --frame-set gives a COPY of
    the spec (the registry object is untouched); impossible combinations exit with a message.
  * select_rows: each of the four row budgets returns the rows of a frozen copy of the pre-R6 block
    (legacy/v3/experiments/evaluate.py:567-594), in the same order.
  * load_model reaches the loader through core.backbones.base at call time (the golden tests replace it there).
  * new_run_dir / write_config: <output>/<stamp>_<tag>/config.json.

Run: python tests/test_common.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.backbones import base as bb  # noqa: E402
from core.backbones import get_backbone  # noqa: E402
from core.data import DATASETS, Sample, get_dataset, stratified_order  # noqa: E402
from experiments import _common  # noqa: E402
from experiments._common import (DataSelection, add_data_args, add_model_args, add_row_args, load_model,  # noqa: E402
                                 new_run_dir, resolve_backbone, resolve_data, rows_of_qtype, select_rows,
                                 write_config)

N_ROWS_PER_QTYPE = 9
ANSWERS = ("0", "1", "2")


def parser_of(frame_set: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    add_data_args(parser, frame_set=frame_set)
    add_model_args(parser)
    add_row_args(parser, limit=0, limit_help="rows")
    return parser


def exits(argv: Sequence[str], unit: Optional[str] = None) -> str:
    """The SystemExit message resolve_data raises for `argv`."""
    try:
        resolve_data(parser_of().parse_args(list(argv)), unit=unit)
    except SystemExit as exc:
        return str(exc)
    raise AssertionError(f"{list(argv)} (unit={unit}) must exit")


def test_flags() -> None:
    args = parser_of().parse_args([])
    assert vars(args) == {"dataset": "mmred", "data_root": None, "config": None, "protocol": None, "n_frames": None,
                          "split": "test", "frame_set": None, "backbone": "qwen2.5-vl-7b", "model": None,
                          "max_pixels": 0, "qtypes": None, "limit": 0, "seed": 0}
    assert "frame_set" not in vars(parser_of(frame_set=False).parse_args([]))
    assert resolve_backbone(args) is get_backbone("qwen2.5-vl-7b")
    swapped = resolve_backbone(parser_of().parse_args(["--model", "/some/path"]))
    assert swapped.model_id == "/some/path" and swapped.name == "qwen2.5-vl-7b"


def test_resolve_data() -> None:
    data = resolve_data(parser_of().parse_args(["--config", "seq_len_8"]))
    assert data == DataSelection(get_dataset("mmred"), Path("data/mmred_hf"), "seq_len_8_test")
    data = resolve_data(parser_of().parse_args(["--n-frames", "16", "--split", "train", "--data-root", "/x"]))
    assert (data.split_name, data.data_root) == ("seq_len_16_train", Path("/x"))
    data = resolve_data(parser_of().parse_args(["--config", "seq_len_8"]), unit="frame")
    assert data.split_name == "seq_len_8_test", "MMReD has no evidence splits: --unit keeps the config split"
    video = ["--dataset", "vnbench"]
    assert resolve_data(parser_of().parse_args(video + ["--n-frames", "8"])).split_name == "uniform_N8_test"
    planted = resolve_data(parser_of().parse_args(video + ["--protocol", "planted", "--n-frames", "64"]))
    assert planted.split_name == "planted_N64_test" and planted.spec is get_dataset("vnbench")
    assert resolve_data(parser_of().parse_args(video), unit="clip5_d1").split_name == "evidence_clip5_d1_test"
    assert "required" in exits([]) and "required" in exits(video)
    assert "not both" in exits(["--config", "seq_len_8", "--n-frames", "8"])
    assert "MMReD's config" in exits(video + ["--config", "seq_len_8"])
    assert "names the split itself" in exits(video + ["--n-frames", "8"], unit="frame")
    assert "one frame set" in exits(["--config", "seq_len_8", "--frame-set", "512"])
    assert "unknown qtypes for mmred: ['nope']" in exits(["--config", "seq_len_8", "--qtypes", "nope"])
    assert "N must be one of" in exits(video + ["--n-frames", "7"]), "the spec's own ValueError is the message"


def test_frame_set_is_a_copy() -> None:
    registered = get_dataset("vnbench")
    data = resolve_data(parser_of().parse_args(["--dataset", "vnbench", "--n-frames", "8", "--frame-set", "512"]))
    assert data.spec is not registered and data.spec.frame_set == "512" and type(data.spec) is type(registered)
    assert registered.frame_set == "native" and DATASETS["vnbench"] is registered


def synthetic_samples(qtypes: Sequence[str]) -> List[Sample]:
    """N_ROWS_PER_QTYPE rows per qtype, answer-sorted inside a qtype as the HF files are (the K0 trap)."""
    samples = []
    for qtype in qtypes:
        for index in range(N_ROWS_PER_QTYPE):
            answer = ANSWERS[index * len(ANSWERS) // N_ROWS_PER_QTYPE]
            qid = f"{qtype}-{index:02d}"
            samples.append(Sample(qid=qid, question="?", answer=answer, qtype=qtype, frame_paths=(), evidence=None,
                                  group=qid))
    return samples


def legacy_rows(samples: List[Sample], spec: Any, split_name: str, *, qtypes: Optional[Sequence[str]], seed: int,
                qids_file: Optional[Path], unit: Optional[str], limit: int, limit_per_qtype: int,
                per_qtype: int) -> Tuple[List[Sample], int]:
    """Frozen copy of the row block of legacy/v3/experiments/evaluate.py (lines 567-594); returns (rows, missing)."""
    n_missing = 0
    if qids_file is not None:
        want = [ln.strip() for ln in qids_file.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
        by = {s.qid: s for s in samples}
        missing = [q for q in want if q not in by]
        strict = unit is None and not split_name.startswith(("planted_", "isolated_"))
        if missing and strict:
            raise SystemExit(f"{len(missing)} qids not in {split_name}: {missing[:5]}")
        n_missing = len(missing)
        samples = [by[q] for q in want if q in by]
    elif limit_per_qtype:
        seen: Dict[str, int] = {}
        keep_rows = []
        for s in samples:
            if seen.get(s.qtype, 0) < limit_per_qtype:
                keep_rows.append(s)
                seen[s.qtype] = seen.get(s.qtype, 0) + 1
        samples = keep_rows
    elif per_qtype:
        keep_rows = []
        for qt in (qtypes or spec.qtypes):
            of_qtype = [s for s in samples if s.qtype == qt]
            keep_rows += stratified_order(of_qtype, seed, key=spec.stratify_key)[:per_qtype]
        samples = keep_rows
    else:
        samples = stratified_order(samples, seed, key=spec.stratify_key)
        if limit:
            samples = samples[:limit]
    return samples, n_missing


def test_select_rows_matches_legacy() -> None:
    cases = [("mmred", "seq_len_8_test", None), ("mmred", "seq_len_8_test", "frame"),
             ("vnbench", "uniform_N8_test", None), ("vnbench", "planted_N8_test", None),
             ("vnbench", "isolated_N8_test", None), ("vnbench", "evidence_frame_test", "frame")]
    with tempfile.TemporaryDirectory() as tmp:
        for dataset, split_name, unit in cases:
            spec = get_dataset(dataset)
            qtypes = list(spec.qtypes[:3])
            samples = synthetic_samples(qtypes)
            data = DataSelection(spec, Path(tmp), split_name)
            strict = unit is None and not spec.skips_rows(split_name)
            qids_ok = Path(tmp) / "qids_ok.txt"
            qids_ok.write_text("# a comment\n" + "\n".join(s.qid for s in samples[::4][::-1]) + "\n\n")
            qids_missing = Path(tmp) / "qids_missing.txt"
            qids_missing.write_text(f"{samples[5].qid}\nnot-a-row\n{samples[1].qid}\nalso-missing\n")
            budgets = [dict(), dict(limit=7), dict(limit_per_qtype=2), dict(per_qtype=4), dict(per_qtype=4, seed=3),
                       dict(seed=5), dict(qids_file=qids_ok), dict(qids_file=qids_ok, limit=3, per_qtype=2)]
            for qtype_arg in (None, qtypes[1:]):
                pool = [s for s in samples if qtype_arg is None or s.qtype in qtype_arg]
                for budget in budgets:
                    knobs = dict(qtypes=qtype_arg, seed=0, qids_file=None, limit=0, limit_per_qtype=0, per_qtype=0)
                    knobs.update(budget)
                    if knobs["qids_file"] is not None and qtype_arg is not None:
                        continue                              # the file names rows outside the qtype filter
                    want, _ = legacy_rows(list(pool), spec, split_name, unit=unit, **knobs)
                    got = select_rows(list(pool), data, strict_qids=strict, **knobs)
                    assert [s.qid for s in got.samples] == [s.qid for s in want], (dataset, split_name, budget)
                    assert got.qids_missing == 0
            knobs = dict(qtypes=None, seed=0, qids_file=qids_missing, limit=0, limit_per_qtype=0, per_qtype=0)
            try:
                want, n_missing = legacy_rows(list(samples), spec, split_name, unit=unit, **knobs)
            except SystemExit as legacy_exit:
                assert strict, (dataset, split_name)
                try:
                    select_rows(list(samples), data, strict_qids=strict, **knobs)
                    assert False, "a missing qid in a strict split must exit"
                except SystemExit as new_exit:
                    assert str(new_exit) == str(legacy_exit)
                continue
            got = select_rows(list(samples), data, strict_qids=strict, **knobs)
            assert not strict and n_missing == got.qids_missing == 2
            assert [s.qid for s in got.samples] == [s.qid for s in want] == [samples[5].qid, samples[1].qid]
    spec = get_dataset("mmred")
    samples = synthetic_samples(spec.qtypes[:2])
    first = rows_of_qtype(samples, spec, spec.qtypes[0], 0, 4)
    assert len(first) == 4 and {s.qtype for s in first} == {spec.qtypes[0]}
    assert len({s.answer for s in first[:3]}) == 3, "class-interleaved: the first three rows hold three answers"


def test_load_model_looks_the_loader_up_at_call_time() -> None:
    spec = get_backbone("qwen2.5-vl-7b")
    calls = []

    def fake_loader(backbone: Any, **_kwargs: Any) -> Any:
        calls.append(backbone)
        image_processor = SimpleNamespace(max_pixels=None, size={"longest_edge": None})
        return SimpleNamespace(processor=SimpleNamespace(image_processor=image_processor))

    original = bb.load_runtime
    bb.load_runtime = fake_loader
    try:
        untouched = load_model(spec)
        bounded = load_model(spec, max_pixels=151200)
    finally:
        bb.load_runtime = original
    assert calls == [spec, spec]
    assert untouched.processor.image_processor.max_pixels is None, "0 leaves the processor's default"
    assert bounded.processor.image_processor.max_pixels == 151200
    assert bounded.processor.image_processor.size["longest_edge"] == 151200


def test_run_dir_and_config() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = new_run_dir(Path(tmp) / "a" / "b", "faithful_fast")
        assert run_dir.is_dir() and run_dir.parent == Path(tmp) / "a" / "b"
        assert re.fullmatch(r"\d{8}_\d{6}_faithful_fast", run_dir.name), run_dir.name
        write_config(run_dir, {"output": Path(tmp), "limit": 3, "qtypes": None})
        assert json.loads((run_dir / "config.json").read_text()) == {"output": tmp, "limit": 3, "qtypes": None}
        write_config(run_dir, {"limit": 4})
        assert json.loads((run_dir / "config.json").read_text()) == {"limit": 4}, "a rewrite replaces the file"
    assert _common.job_tag() == os.environ.get("SLURM_JOB_ID", "local")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("ALL OK")
