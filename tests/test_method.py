"""CPU tests for the method's entry points (core/method.py: make_reader, scan, read, one_pass, two_pass; restructure
step R7) on the tiny random Qwen2.5-VL of tests/test_fastpath.py. The run-dir goldens pin what evaluate.py writes
through these functions; this file pins their own contract:

  * make_reader builds the Reader evaluate.py used to assemble inline; hooks only on request.
  * one_pass: the plain arm is the benchmark's own read (== read() of all frames); a fenced arm gives the same answer
    on the dense path and on the batched path; the gated arm's keep list is the sample's evidence labels.
  * two_pass == scan, then read of the kept frames; a gate callable and merge_runs decide what is read.
  * dense_forward (R9) is the masked forward the scripts spelled out: same logits and slot states as the
    FenceHooks-based forward of tests/test_fastpath.py::_dense, bit for bit; no hook is left on the model.
  * SkipRow carries the counter evaluate.py files a row under (gate_skip / too_long / layout_skip); misuse of an
    argument is a ValueError, not a skip.

Run: python tests/test_method.py   (skips when the Qwen2.5-VL config / processor are not cached)
"""
from __future__ import annotations

import contextlib
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

_REPO = Path(__file__).resolve().parents[1]
for _path in (str(_REPO), str(_REPO / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import test_fastpath as tiny  # noqa: E402
from core.backbones import get_backbone  # noqa: E402
from core.backbones.runtime import ModelRuntime  # noqa: E402
from core.data import Sample, get_dataset  # noqa: E402
from core.backbones import base as bb  # noqa: E402
from core.method import (PassResult, Reader, SkipRow, dense_forward, kept_sample, make_reader, one_pass,  # noqa: E402
                         oracle_keep, read, scan, two_pass)
from core.prompt import ARMS, SYSTEM_PROMPT, Arm, build_messages  # noqa: E402

N_FRAMES = 5
EVIDENCE = frozenset({1, 3})
MAX_NEW = 4
SLOT_LAYER = 1                       # decoder module a gate callable reads in these tests
LOGIT_TOLERANCE = 1e-4               # dense vs batched first-token logits, relative to their scale (float32)
FRAME_TIMES = (0.1, 0.4, 0.7, 3.2, 5.5)     # s: frames 0-2 share the first NEEDLE_DUR window


def tiny_runtime() -> Optional[ModelRuntime]:
    pair = tiny._tiny()
    if pair is None:
        return None
    model, processor = pair
    return ModelRuntime(model_name="tiny", processor=processor, model=model, spec=get_backbone("qwen2.5-vl-7b"))


def write_sample(root: Path, evidence: Any = EVIDENCE) -> Sample:
    """An MMReD-shaped sample whose frames are noise images under `root`."""
    paths = []
    for index, image in enumerate(tiny._frames(N_FRAMES)):
        path = root / f"frame_{index + 1:04d}.png"
        image.save(path)
        paths.append(path)
    return Sample(qid="q0", question=tiny.Q, answer="2", qtype="steps_in_room", frame_paths=tuple(paths),
                  evidence=evidence, group="q0", meta={"times": list(FRAME_TIMES)})


@contextlib.contextmanager
def readers(runtime: ModelRuntime, readout: str = "generate") -> Iterator[Tuple[Reader, Reader]]:
    """(reader without hooks, reader with hooks) on MMReD; the hooks are removed on exit."""
    spec = get_dataset("mmred")
    plain = make_reader(runtime, spec, readout=readout, max_new=MAX_NEW)
    hooked = make_reader(runtime, spec, readout=readout, max_new=MAX_NEW, hooks=True)
    try:
        yield plain, hooked
    finally:
        hooked.hooks.remove()


def skip_reason(call: Any, *args: Any, **kwargs: Any) -> str:
    try:
        call(*args, **kwargs)
    except SkipRow as skip:
        return skip.reason
    raise AssertionError("expected SkipRow")


def raises_value_error(call: Any, *args: Any, **kwargs: Any) -> bool:
    try:
        call(*args, **kwargs)
    except SkipRow:
        return False
    except ValueError:
        return True
    return False


def test_make_reader() -> None:
    runtime = tiny_runtime()
    if runtime is None:
        return
    spec = get_dataset("mmred")
    with readers(runtime) as (plain, hooked):
        assert plain.hooks is None and hooked.hooks is not None
        assert plain.model is runtime.model and plain.base_model is runtime.model and plain.spec is spec
        assert plain.bspec is runtime.spec and plain.readout is None and plain.max_new == MAX_NEW
        assert plain.eos_id == int(runtime.tokenizer.eos_token_id) and plain.stop_fn == spec.stop_decoding
    letters = make_reader(runtime, get_dataset("vnbench"), readout="letters")
    assert letters.readout is not None and set(letters.readout.ids_by_letter) == set("ABCDE")
    assert raises_value_error(make_reader, replace(runtime, spec=None), spec)


def test_one_pass_plain_is_the_benchmark_read() -> None:
    runtime = tiny_runtime()
    if runtime is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        sample = write_sample(Path(tmp))
        with readers(runtime) as (plain, _):
            answer = one_pass(plain, sample, ARMS["plain"])
            raw, first_logits, n_tokens = read(plain, sample)
            assert isinstance(answer, PassResult) and (answer.raw, answer.tokens) == (raw, n_tokens)
            assert answer.first_logits is None and first_logits is None, "generation returns text only"
            assert answer.gate_keep is None and answer.read_keep is None and answer.tokens_per_frame is None
        with readers(runtime, readout="letters") as (plain, _):
            answer = one_pass(plain, sample, ARMS["qfirst"])
            assert answer.raw == "" and answer.first_logits is not None and answer.first_logits.dim() == 1


def test_one_pass_dense_and_batched_agree() -> None:
    runtime = tiny_runtime()
    if runtime is None:
        return
    oracle = [index in EVIDENCE for index in range(N_FRAMES)]
    with tempfile.TemporaryDirectory() as tmp:
        sample = write_sample(Path(tmp))
        for arm_name, want_keep in (("fenced_qfirst", None), ("fenced_qlast", None), ("gated", oracle)):
            arm = ARMS[arm_name]
            with readers(runtime) as (plain, hooked):
                dense = one_pass(hooked, sample, arm)
                batched = one_pass(plain, sample, arm, fast=True)
                assert dense.raw == batched.raw, (arm_name, dense.raw, batched.raw)
                assert dense.gate_keep == batched.gate_keep == want_keep and batched.read_keep == want_keep
                hidden = 0 if want_keep is None else N_FRAMES - sum(want_keep)
                assert batched.tokens == dense.tokens - hidden * batched.tokens_per_frame
                assert dense.tokens_per_frame is None
            with readers(runtime, readout="letters") as (plain, hooked):
                dense = one_pass(hooked, sample, arm)
                batched = one_pass(plain, sample, arm, fast=True)
                gap = float((dense.first_logits - batched.first_logits).abs().max())
                scale = max(1.0, float(dense.first_logits.abs().max()))
                assert dense.raw == "" and gap < LOGIT_TOLERANCE * scale, (arm_name, gap, scale)
            print(f"  {arm_name}: dense == batched ({dense.tokens} vs {batched.tokens} tokens)")


def test_two_pass_is_scan_then_read() -> None:
    runtime = tiny_runtime()
    if runtime is None:
        return
    oracle = [index in EVIDENCE for index in range(N_FRAMES)]
    with tempfile.TemporaryDirectory() as tmp:
        sample = write_sample(Path(tmp))
        with readers(runtime) as (plain, _):
            answer = two_pass(plain, sample)
            found = scan(plain, sample, oracle)
            raw, _, n_tokens = read(plain, kept_sample(sample, oracle))
            assert found.keep == oracle == oracle_keep(sample) and found.text == "", "the scan decodes nothing"
            assert (answer.raw, answer.tokens) == (raw, n_tokens)
            assert answer.gate_keep == answer.read_keep == oracle and answer.tokens_per_frame == found.tokens_block

            seen: List[Tuple[int, Tuple[int, ...]]] = []

            def first_three(states: Dict[int, torch.Tensor], first: int) -> Sequence[bool]:
                seen.append((first, tuple(states[SLOT_LAYER].shape)))
                return [first + offset < 3 for offset in range(states[SLOT_LAYER].shape[0])]

            gated = two_pass(plain, sample, first_three, capture_layers=[SLOT_LAYER])
            assert gated.gate_keep == gated.read_keep == [True, True, True, False, False]
            assert seen and seen[0][0] == 0 and sum(shape[0] for _, shape in seen) == N_FRAMES
            seen.clear()
            merged = two_pass(plain, sample, first_three, capture_layers=[SLOT_LAYER], merge_runs=True)
            assert merged.gate_keep == [True, True, True, False, False], "the gate's own count is kept"
            assert merged.read_keep == [False, True, False, False, False], "one frame per second: the one nearest 0.5 s"
            assert merged.tokens < gated.tokens


def test_dense_forward_is_the_inline_forward() -> None:
    runtime = tiny_runtime()
    if runtime is None:
        return
    model, backbone = runtime.model, runtime.spec
    frames = tiny._frames(N_FRAMES)
    layers = list(tiny.get_layers(model))
    hooks_before = [len(layer._forward_hooks) + len(layer._forward_pre_hooks) for layer in layers]
    cases = (("question-first", None), ("question-first", [True, False, True, False, True]), ("paper", None))
    for layout, keep in cases:
        want_logits, want_slots, _, n_tokens, blocks = tiny._dense(model, runtime.processor, backbone, frames, layout,
                                                                   keep)
        enc = bb.encode(backbone, runtime.processor,
                        build_messages(frames, tiny.Q, layout=layout, system_prompt=SYSTEM_PROMPT))
        fin = bb.blocks(backbone, enc["input_ids"][0], bb.special_ids(backbone, runtime.processor), layout)[1]
        with readers(runtime) as (plain, hooked):
            mask, position_ids = bb.fenced_setup(backbone, model, enc, blocks, fin, keep)
            fenced = dense_forward(hooked, enc, mask=mask, position_ids=position_ids, capture_layers=[tiny.CAP])
            slots = fenced.hidden[tiny.CAP][bb.slots(blocks, backbone)]
            assert torch.equal(fenced.logits, want_logits.float().cpu()), (layout, keep)
            assert torch.equal(slots, want_slots) and fenced.hidden[tiny.CAP].shape[0] == n_tokens
            assert raises_value_error(dense_forward, plain, enc, mask=mask, position_ids=position_ids)
            open_forward = dense_forward(plain, enc)
            with torch.inference_mode():
                reference = model(**enc, use_cache=False).logits[0, -1].float().cpu()
            assert torch.equal(open_forward.logits, reference) and open_forward.hidden == {}
            assert not torch.equal(open_forward.logits, fenced.logits), "the fence changes the forward"
    hooks_after = [len(layer._forward_hooks) + len(layer._forward_pre_hooks) for layer in layers]
    assert hooks_after == hooks_before, "dense_forward and the readers leave no hook behind"


def test_skips_and_misuse() -> None:
    runtime = tiny_runtime()
    if runtime is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        sample = write_sample(Path(tmp))
        unlabelled = replace(sample, evidence=None)
        with readers(runtime) as (plain, hooked):
            assert skip_reason(one_pass, hooked, unlabelled, ARMS["gated"]) == "gate_skip"
            assert skip_reason(one_pass, plain, unlabelled, ARMS["gated"], fast=True) == "gate_skip"
            assert skip_reason(two_pass, plain, unlabelled) == "gate_skip"
            assert one_pass(plain, unlabelled, ARMS["fenced_qfirst"], fast=True).gate_keep is None, "no gate, no labels"
            assert skip_reason(one_pass, hooked, sample, ARMS["fenced_qfirst"], max_seq_tokens=10) == "too_long"
            assert skip_reason(one_pass, plain, sample, ARMS["gated"], fast=True, max_seq_tokens=10) == "too_long"
            # dense order of the checks (legacy evaluate.py): the token bound comes before the oracle's labels
            assert skip_reason(one_pass, hooked, unlabelled, ARMS["gated"], max_seq_tokens=10) == "too_long"
            assert one_pass(plain, sample, ARMS["plain"], max_seq_tokens=10).tokens > 10, "unfenced: no bound"

            def refuses(states: Dict[int, torch.Tensor], first: int) -> Sequence[bool]:
                raise ValueError("this gate refuses")

            try:
                two_pass(plain, sample, refuses, capture_layers=[SLOT_LAYER])
                assert False, "a ValueError of the scan must surface as SkipRow"
            except SkipRow as skip:
                assert (skip.reason, skip.detail) == ("layout_skip", "this gate refuses") and str(skip) == skip.detail
            assert raises_value_error(one_pass, plain, sample, ARMS["plain"], fast=True)
            assert raises_value_error(one_pass, hooked, sample, ARMS["gated"], [True] * N_FRAMES)
            assert raises_value_error(one_pass, plain, sample, Arm("odd", "paper", False, "oracle"))
            assert raises_value_error(one_pass, plain, sample, ARMS["fenced_qfirst"]), "dense fenced needs hooks"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("ALL OK")
