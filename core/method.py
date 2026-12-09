"""THE method: fence, gate, read. The building blocks were moved verbatim from experiments/evaluate.py (2026-12,
restructure step R4); the entry points at the bottom are what that script's row loop did inline (step R7). Frozen
original: legacy/v3/experiments/evaluate.py.

  entry points  make_reader, scan, read, one_pass, two_pass -> PassResult; SkipRow, oracle_keep;
                dense_forward -> DenseOutput (the one masked dense forward every script shares)
  readouts      LetterReadout, letter_readout, option_letters, answer_of; READOUTS, generated_text (free
                generation, or core.constrained.ConstrainedDecoder under the dataset's answer form)
  kept frames   kept_sample, merge_kept_runs, kept_indices, load_kept_sets, original_index
  the read      Reader, ReadGeometry, ReadResult, read (read_unfenced / read_with_geometry behind it),
                first_logits_dense, first_logits_fenced
  the gate      LinearGate, load_gate (the gate_fit --save-gate npz contract)

    reader = make_reader(runtime, spec, hooks=True)
    answer = two_pass(reader, sample)                    # oracle gate; keep=<LinearGate> for a fitted one
    answer = one_pass(reader, sample, ARMS["plain"])     # the benchmark's own read

Pinned by tests/test_readout.py, tests/test_gate_model.py, tests/test_method.py and the run-dir goldens of
tests/test_evaluate_golden.py.
"""
from __future__ import annotations

import contextlib
import csv
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel

from .backbones import base as bb
from .backbones.runtime import ModelRuntime, get_layers
from .constrained import ConstrainedDecoder
from .data.base import DatasetSpec, Sample
from .data.videoqa import NEEDLE_DUR
from .fastpath import FastResult, fenced_forward
from .fence import FENCED_SDPA, FenceHooks, Span, build_block_mask, greedy_decode, reset_positions
from .prompt import Arm, build_messages


READOUTS = ("generate", "letters", "constrained")   # free text | first-token letter choice | held to the answer form
OPTION_LETTERS = "ABCDE"                     # core.data.mcq.OPTIONS: at most five lettered choices on every MCQ dataset
LETTER_SPELLINGS = ("{letter}", " {letter}")  # how a letter can start the answer; only single-token spellings count
TWO_PASS_LAYOUT = "paper"                    # the official layout (frames, then the question): regime E's read
POSITION_MODES = ("packed", "original", "reset", "packed-far-question", "spread-adjacent-question")
MASK_MODES = ("causal", "fenced")
CAPTION_MODES = ("none", "timestamps")
TIMESTAMP_CAPTION = "<{t:06.1f} seconds>"    # the Qwen3-VL video template's form, fixed width so every caption has one length
FRAMES_OF_MODE = {"original": "original", "packed-far-question": "packed", "spread-adjacent-question": "original"}
QUESTION_OF_MODE = {"original": "far", "packed-far-question": "far", "spread-adjacent-question": "adjacent"}


@dataclass(frozen=True)
class LetterReadout:
    """Forced choice at the first answer token: the logit of each option letter (its best single-token
    spelling), argmax over the letters the question offers. No generation, no parsing."""
    ids_by_letter: Dict[str, List[int]]

    def predict(self, first_logits: torch.Tensor, letters: str) -> Tuple[str, float]:
        """(letter, margin): the best letter and its logit lead over the runner-up."""
        scores = torch.stack([first_logits[self.ids_by_letter[letter]].max() for letter in letters])
        order = scores.argsort(descending=True)
        margin = float(scores[order[0]] - scores[order[1]]) if len(letters) > 1 else float("inf")
        return letters[int(order[0])], margin


def letter_readout(tokenizer: Any, letters: str = OPTION_LETTERS) -> LetterReadout:
    """The option letters' first-token ids for this tokenizer (LETTER_SPELLINGS; fails if a letter has none)."""
    ids_by_letter: Dict[str, List[int]] = {}
    for letter in letters:
        ids = []
        for spelling in LETTER_SPELLINGS:
            token_ids = tokenizer(spelling.format(letter=letter), add_special_tokens=False).input_ids
            if len(token_ids) == 1:
                ids.append(int(token_ids[0]))
        if not ids:
            raise SystemExit(f"option letter {letter!r} is not a single token for this tokenizer; "
                             "--readout letters cannot run")
        ids_by_letter[letter] = ids
    return LetterReadout(ids_by_letter)


def option_letters(sample: Sample) -> str:
    """The letters a multiple-choice sample can answer with (meta['choices'] holds the lettered options)."""
    choices = sample.meta.get("choices")
    if not choices:
        raise SystemExit(f"--readout letters needs multiple-choice rows with meta['choices']; {sample.qid} has none")
    return OPTION_LETTERS[: len(choices)]


def kept_sample(sample: Sample, keep: Sequence[bool]) -> Sample:
    """The sample reduced to the frames the gate kept, in time order: what the two-pass read sees. meta keeps the
    kept indices and the scan's frame count (`scan_frames`), which the original-positions read needs."""
    kept = [t for t, flag in enumerate(keep) if flag]
    meta = {**sample.meta, "protocol": "two-pass", "kept": kept, "scan_frames": len(keep)}
    if "times" in sample.meta:
        meta["times_read"] = [sample.meta["times"][t] for t in kept]
    return replace(sample, frame_paths=tuple(sample.frame_paths[t] for t in kept), evidence=None, meta=meta)


def merge_kept_runs(keep: Sequence[bool], times: Sequence[float], window: float = NEEDLE_DUR) -> List[bool]:
    """One kept frame per `window` seconds of video time: kept frames are bucketed by floor(t / window) and the one
    nearest its bucket's centre survives. A needle is on screen for NEEDLE_DUR from an integer second, so on a dense
    grid its 6-7 sampled frames share one bucket while a needle in the next second gets its own; planted rows (one
    frame per needle, fillers >= 1 s away) pass through unchanged."""
    best_by_bucket: Dict[int, int] = {}
    for t, (flag, time) in enumerate(zip(keep, times)):
        if not flag:
            continue
        bucket = int(time // window)
        centre = (bucket + 0.5) * window
        if bucket not in best_by_bucket or abs(time - centre) < abs(times[best_by_bucket[bucket]] - centre):
            best_by_bucket[bucket] = t
    survivors = set(best_by_bucket.values())
    return [t in survivors for t in range(len(keep))]


def original_index(blocks: Sequence[Span], fin_start: int, kept: Sequence[int], n_frames: int,
                   seq_len: int, frames: str = "original") -> List[int]:
    """Token index map from the kept-frame prompt into an n_frames prompt: the prefix stays, kept block j becomes
    block kept[j] (frames="original") or block j (frames="packed"), the tail follows all n_frames blocks. The frames
    of one video share a grid, so the blocks must be equal and adjacent; anything else is refused rather than mapped
    wrongly."""
    if len(blocks) != len(kept):
        raise ValueError(f"{len(blocks)} frame blocks in the prompt for {len(kept)} kept frames")
    first = blocks[0][0]
    block_len = blocks[0][1] - first
    expected = [(first + j * block_len, first + (j + 1) * block_len) for j in range(len(kept))]
    if list(blocks) != expected or fin_start != expected[-1][1]:
        raise ValueError(f"frame blocks are not equal and adjacent: {list(blocks)}, tail at {fin_start}")
    prefix = list(range(first))
    block_of = list(kept) if frames == "original" else list(range(len(kept)))
    frame_index = [first + t * block_len + offset for t in block_of for offset in range(block_len)]
    full_tail_start = first + n_frames * block_len
    tail = [full_tail_start + offset for offset in range(seq_len - fin_start)]
    return prefix + frame_index + tail


def caption_blocks(blocks: Sequence[Span], caption_len: int) -> List[Span]:
    """Each frame block extended backwards over its caption, so caption and frame move (reset) and mask (fence)
    together."""
    if caption_len <= 0 or blocks[0][0] < caption_len:
        raise ValueError(f"caption length {caption_len} does not fit before the first block at {blocks[0][0]}")
    return [(start - caption_len, end) for start, end in blocks]


@dataclass(frozen=True)
class ReadGeometry:
    """How the kept frames are laid out for the read: where their tokens sit, whether frames see each other, and
    whether each frame carries its time as text."""
    positions: str = "packed"
    mask: str = "causal"
    captions: str = "none"

    @property
    def is_plain(self) -> bool:
        return self == ReadGeometry()

    @property
    def tag(self) -> str:
        parts = ([] if self.positions == "packed" else [self.positions]) + (["fenced"] if self.mask == "fenced" else [])
        parts += ["ts"] if self.captions == "timestamps" else []
        return "".join("_" + part for part in parts)


def full_prompt_inputs(enc: Dict[str, Any], block: Span, fin_start: int, n_frames: int) -> Dict[str, Any]:
    """The kept-frame prompt rebuilt as the full n_frames prompt (prefix + n_frames copies of its first block + tail),
    as text and grid only: what the model's own position rule reads (no pixels)."""
    ids = enc["input_ids"][0]
    full_ids = torch.cat([ids[: block[0]], ids[block[0]: block[1]].repeat(n_frames), ids[fin_start:]]).unsqueeze(0)
    inputs = {"input_ids": full_ids, "attention_mask": torch.ones_like(full_ids)}
    if "image_grid_thw" in enc:
        inputs["image_grid_thw"] = enc["image_grid_thw"][:1].repeat(n_frames, 1)
    return inputs


def positions_with_tail(pos: torch.Tensor, seq_len: int) -> torch.Tensor:
    """pos (…, L) extended to seq_len tokens: generated tokens continue after the last position on every axis, the
    model's own rule for text after the prompt."""
    have = int(pos.shape[-1])
    if seq_len <= have:
        return pos[..., :seq_len]
    extra = torch.arange(1, seq_len - have + 1, device=pos.device, dtype=pos.dtype)
    return torch.cat([pos, pos[..., -1:] + extra], dim=-1)


@dataclass(frozen=True)
class Reader:
    """The model side of a read: handles and decoding knobs that every sample shares."""
    model: Any
    base_model: Any
    tokenizer: Any
    processor: Any
    bspec: Any
    spec: Any
    sid: Any
    hooks: Optional[FenceHooks]
    readout: Optional["LetterReadout"]
    max_new: int
    eos_id: int
    stop_fn: Any
    device: Any
    constrained: Optional[ConstrainedDecoder] = None     # set by readout="constrained"; unfenced generation only


@dataclass(frozen=True)
class DenseOutput:
    """What one dense forward gives back."""
    logits: torch.Tensor                 # [vocab] float32 on cpu: the next-token logits at the last position
    hidden: Dict[int, torch.Tensor]      # decoder module -> [seq, hidden] output states of the captured modules


def dense_forward(reader: Reader, enc: Dict[str, Any], *, mask: Any = None,
                  position_ids: Optional[torch.Tensor] = None, capture_layers: Sequence[int] = ()) -> DenseOutput:
    """One forward over the whole encoded prompt, nothing decoded (restructure step R9: the block evaluate.py,
    gate_capture.py, probe_attention.py and probe_hahn.py each spelled out).

    `mask` (a block mask, or Gemma's {attention_type: mask}; with `position_ids` it is what bb.fenced_setup returns)
    is injected into every decoder layer through reader.hooks and replaces the prompt's own attention_mask. Only
    then is the sdpa backend restricted to FENCED_SDPA: a 4-D additive mask needs the EFFICIENT / MATH kernels,
    and a mask-free long prompt under MATH materialises the full score matrix (the 40 GiB OOM of 2026-09-22).
    `capture_layers` are decoder module indices (FenceHooks' convention: legacy layer L = module L - 1)."""
    if mask is not None and reader.hooks is None:
        raise ValueError("a masked forward needs the mask hooks: make_reader(..., hooks=True)")
    device = enc["input_ids"].device
    inputs = {key: value for key, value in enc.items() if key != "attention_mask"} if mask is not None else dict(enc)
    captured: Dict[int, torch.Tensor] = {}

    def store(module: int) -> Callable[..., None]:
        def hook(_layer: Any, _inputs: Any, output: Any) -> None:
            captured[module] = (output[0] if isinstance(output, (tuple, list)) else output).detach()
        return hook

    layers = get_layers(reader.model) if capture_layers else ()
    handles = [layers[module].register_forward_hook(store(module)) for module in capture_layers]
    if mask is not None:
        reader.hooks.set_mask(mask, device)
    try:
        with torch.inference_mode(), (sdpa_kernel(FENCED_SDPA) if mask is not None else contextlib.nullcontext()):
            out = reader.model(**inputs, position_ids=position_ids.to(device) if position_ids is not None else None,
                               use_cache=False)
    finally:
        if mask is not None:
            reader.hooks.clear_mask()
        for handle in handles:
            handle.remove()
    return DenseOutput(logits=out.logits[0, -1].float().cpu(),
                       hidden={module: captured[module][0] for module in capture_layers})


def first_logits_dense(reader: Reader, enc: Dict[str, Any]) -> torch.Tensor:
    """Next-token logits at the prompt's last position: one unfenced forward, no decoding."""
    return dense_forward(reader, enc).logits


SetupFn = Callable[[Dict[str, Any]], Tuple[torch.Tensor, torch.Tensor]]   # inputs -> (mask_2d, position_ids): greedy_decode's


def first_logits_fenced(reader: Reader, enc: Dict[str, Any], setup_fn: SetupFn) -> torch.Tensor:
    """Next-token logits at the prompt's last position under the fence: the first step of core.fence.greedy_decode
    (setup_fn builds mask + positions from the inputs greedy_decode would pass it) without the decoding loop."""
    ids = enc["input_ids"]
    cur: Dict[str, Any] = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    for key in reader.bspec.passthrough_keys:
        if key in enc:
            cur[key] = enc[key]
    mask, pos = setup_fn(cur)
    return dense_forward(reader, cur, mask=mask, position_ids=pos).logits


def kept_indices(keep: Sequence[bool]) -> str:
    """The gate's kept frame indices as the eval.csv `kept` column (space-separated; no commas in csv text)."""
    return " ".join(str(t) for t, flag in enumerate(keep) if flag)


def load_kept_sets(paths: Sequence[Path]) -> Dict[str, List[int]]:
    """qid -> kept frame indices from finished two-pass runs' eval.csv files (their `kept` column), for --kept-from:
    another reader re-reads exactly the frames an earlier scan kept. A row kept nothing when the column is blank."""
    kept: Dict[str, List[int]] = {}
    for path in paths:
        if not path.exists():
            raise SystemExit(f"--kept-from: {path} does not exist")
        with path.open(newline="") as fh:
            for row in csv.DictReader(fh):
                if "kept" not in row:
                    raise SystemExit(f"--kept-from: {path} has no `kept` column (not a two-pass eval.csv)")
                kept[row["qid"]] = [int(t) for t in row["kept"].split()] if row["kept"] else []
    return kept


def answer_of(readout: Optional[LetterReadout], spec: Any, sample: Sample, raw: str,
              first_logits: Optional[torch.Tensor]) -> Tuple[Optional[str], str]:
    """(prediction, margin): the dataset's parser on the generated text, or the letter readout on the
    first-token logits with its margin as csv text ('' under generation)."""
    if readout is None:
        return spec.parse(raw), ""
    letter, margin = readout.predict(first_logits, option_letters(sample))
    return letter, f"{margin:.3f}"


ReadResult = Tuple[str, Optional[torch.Tensor], int]   # (generated text, first-token logits, prompt tokens)


def with_timestamps(turn: Dict[str, Any], times: Sequence[float]) -> Dict[str, Any]:
    """The user turn with a timestamp caption before each of its images."""
    content: List[Dict[str, Any]] = []
    frame = 0
    for item in turn["content"]:
        if item["type"] == "image":
            content.append({"type": "text", "text": TIMESTAMP_CAPTION.format(t=times[frame])})
            frame += 1
        content.append(item)
    return {**turn, "content": content}


def encode_read(reader: Reader, sample: Sample, captions: str = "none") -> Dict[str, Any]:
    """The sample's frames and question in the official layout, encoded for the model; with captions="timestamps"
    each frame is preceded by its time (meta["times_read"], the kept frames' times)."""
    messages = build_messages(reader.spec.frames(sample), reader.spec.question_text(sample), layout=TWO_PASS_LAYOUT,
                              system_prompt=reader.spec.system_prompt)
    if captions == "timestamps":
        messages[-1] = with_timestamps(messages[-1], sample.meta["times_read"])
    return bb.encode(reader.bspec, reader.processor, messages, reader.device)


def generated_text(reader: Reader, enc: Dict[str, Any], sample: Sample) -> str:
    """The answer text of an unfenced prompt: free greedy generation, or, under the constrained readout, the
    dataset's answer prefix forced and the continuation held to the sample's answer form (the text then starts
    with that prefix, so the dataset's parser reads it like any other output)."""
    if reader.constrained is None:
        n_tokens = int(enc["input_ids"].shape[1])
        generated = reader.model.generate(**enc, max_new_tokens=reader.max_new, do_sample=False,
                                          pad_token_id=reader.eos_id)
        return reader.tokenizer.decode(generated[0, n_tokens:], skip_special_tokens=True)
    form = reader.spec.answer_form(sample)
    if form is None:
        raise ValueError(f"{reader.spec.name} states no answer form (row {sample.qid}): no constrained readout")
    prefix = reader.spec.answer_prefix
    prefix_ids = reader.tokenizer(prefix, add_special_tokens=False).input_ids
    return prefix + reader.constrained.generate(reader.model, enc, prefix_ids, form, eos_id=reader.eos_id,
                                                max_new=reader.max_new)


def refuse_constrained(reader: Reader, path: str) -> None:
    """The constrained readout decodes through model.generate; the cache-free fenced decoders do not take it."""
    if reader.constrained is not None:
        raise ValueError(f"the constrained readout reads unfenced generation only, not {path}")


def read_unfenced(reader: Reader, sample: Sample) -> ReadResult:
    """The plain read of a sample's frames. Generation when the reader has no letter readout, else one forward for the
    letter logits (the text stays empty)."""
    enc = encode_read(reader, sample)
    n_tokens = int(enc["input_ids"].shape[1])
    if reader.readout is not None:
        return "", first_logits_dense(reader, enc), n_tokens
    with torch.inference_mode():
        text = generated_text(reader, enc, sample)
    return text, None, n_tokens


def mapped_positions(reader: Reader, enc: Dict[str, Any], blocks: Sequence[Span], fin_start: int, kept: Sequence[int],
                     n_frames: int, mode: str) -> torch.Tensor:
    """Position ids of the kept-frame prompt gathered from a longer prompt rebuilt around it: the model's own rule on
    prefix + n copies of the first block + tail, read at the kept tokens. Under M-RoPE a block spans 2 + max(H, W)
    positions, not its token count, which is why the rule is called and not copied. mode "original": kept block j at
    block kept[j] of the n_frames scan prompt, question after all of them; "packed-far-question": blocks 0..k-1,
    question after all n_frames; "spread-adjacent-question": blocks kept[j], question right after the last of them."""
    frames, question = FRAMES_OF_MODE[mode], QUESTION_OF_MODE[mode]
    n_full = n_frames if question == "far" else kept[-1] + 1
    index = original_index(blocks, fin_start, kept, n_full, int(enc["input_ids"].shape[1]), frames)
    full_pos = bb.base_positions(reader.bspec, reader.base_model, full_prompt_inputs(enc, blocks[0], fin_start, n_full))
    return full_pos[..., torch.tensor(index, device=full_pos.device)]


def read_positions(reader: Reader, enc: Dict[str, Any], blocks: Sequence[Span], fin_start: int, sample: Sample,
                   mode: str) -> torch.Tensor:
    """The read's position ids under one of POSITION_MODES."""
    base = bb.base_positions(reader.bspec, reader.base_model, enc)
    if mode == "packed":
        return base
    if mode == "reset":
        return reset_positions(base, blocks, fin_start)
    return mapped_positions(reader, enc, blocks, fin_start, sample.meta["kept"], sample.meta["scan_frames"], mode)


def read_with_geometry(reader: Reader, sample: Sample, geometry: ReadGeometry) -> ReadResult:
    """The two-pass read under a chosen geometry: cache-free decoding through core.fence.greedy_decode with the mask
    and positions rebuilt every step (the hooks must be installed). The caption length, when captions are on, is
    measured against the same prompt without them."""
    if reader.hooks is None:
        raise ValueError("a two-pass read with a non-default geometry needs the fence hooks installed")
    refuse_constrained(reader, "a two-pass read with a non-default geometry")
    enc = encode_read(reader, sample, geometry.captions)
    n_tokens = int(enc["input_ids"].shape[1])
    blocks, fin_start = bb.blocks(reader.bspec, enc["input_ids"][0].cpu(), reader.sid, TWO_PASS_LAYOUT)
    if geometry.captions == "timestamps":
        bare = encode_read(reader, sample, "none")["input_ids"][0].cpu()
        bare_first = bb.blocks(reader.bspec, bare, reader.sid, TWO_PASS_LAYOUT)[0][0][0]
        blocks = caption_blocks(blocks, blocks[0][0] - bare_first)
    pos = read_positions(reader, enc, blocks, fin_start, sample, geometry.positions)
    fence = list(blocks) if geometry.mask == "fenced" else []

    def setup(cur: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = int(cur["input_ids"].shape[1])
        return build_block_mask(seq, fence, []), positions_with_tail(pos, seq)

    if reader.readout is not None:
        return "", first_logits_fenced(reader, enc, setup), n_tokens
    with torch.inference_mode():                 # greedy_decode builds no context of its own; without this, autograd
        raw = greedy_decode(reader.model, reader.hooks, enc, setup, tokenizer=reader.tokenizer,   # state piles up per row
                            max_new=reader.max_new, eos_id=reader.eos_id, stop_fn=reader.stop_fn,
                            passthrough_keys=reader.bspec.passthrough_keys)
    return raw, None, n_tokens


def read(reader: Reader, sample: Sample, geometry: ReadGeometry = ReadGeometry()) -> ReadResult:
    """The read of the gate's kept frames: the plain packed read (the official k-frame prompt, model.generate) or the
    chosen geometry. An empty gate leaves a text-only prompt with nothing to lay out, so it is read plain either way."""
    if geometry.is_plain or not sample.frame_paths:
        return read_unfenced(reader, sample)
    return read_with_geometry(reader, sample, geometry)


class LinearGate:
    """A fitted linear gate (experiments/gate_fit.py --save-gate) as the batched path's keep callable: block t is kept
    iff ((x_t - mu) / sd) . w + b > 0 on its slot state at the gate layer (legacy numbering L = decoder module L - 1).
    The rule of the SPARSE S8/S9 rows (legacy/v1/scripts/sparse/train_sft_gated.py::infer_gate), pinned by
    tests/test_gate_model.py. The path calls it once per chunk of blocks with the chunk's first block index."""

    def __init__(self, module: int, mu: torch.Tensor, sd: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> None:
        self.module = module
        self.mu, self.sd, self.w, self.b = mu, sd, w, b

    def __call__(self, states: Dict[int, torch.Tensor], first: int) -> List[bool]:
        x = states[self.module].float().cpu()
        scores = ((x - self.mu) / self.sd) @ self.w + self.b
        return (scores > 0).tolist()


def load_gate(path: Path) -> Tuple[LinearGate, List[int]]:
    """(gate, capture layers) from a gate_fit --save-gate npz: layer in legacy numbering, mu, sd, w, b."""
    g = np.load(path)
    mod = int(g["layer"]) - 1
    mu, sd, w, b = (torch.as_tensor(np.asarray(g[k]), dtype=torch.float32) for k in ("mu", "sd", "w", "b"))
    return LinearGate(mod, mu, sd, w, b), [mod]


# ------------------------------------------------------------------ entry points (restructure step R7)

Keep = Union[None, Sequence[bool], Callable[[Dict[int, torch.Tensor], int], Sequence[bool]]]   # fenced_forward's keep


class SkipRow(Exception):
    """This sample cannot be read on the chosen path. `reason` is the counter a report files it under: gate_skip
    (the oracle gate needs evidence labels the sample does not have), layout_skip (the prompt does not split into
    one block per frame, or the read's geometry refuses it), too_long (over the token bound, or out of memory).
    `detail` is worth printing when it is not empty."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class PassResult:
    """What one_pass / two_pass return for one sample."""
    raw: str                                    # the generated text ("" when only the first logits were taken)
    first_logits: Optional[torch.Tensor]        # the first answer token's logits (None when only text was generated)
    tokens: int                                 # prompt tokens of the forward that produced the answer
    gate_keep: Optional[List[bool]] = None      # the gate's decision per frame; None = the arm has no gate
    read_keep: Optional[List[bool]] = None      # the frames the answer was read from (two-pass: after merge_runs)
    tokens_per_frame: Optional[int] = None      # batched path: the tokens of one frame block


def make_reader(runtime: ModelRuntime, spec: DatasetSpec, *, readout: str = "generate", max_new: int = 24,
                hooks: bool = False) -> Reader:
    """The Reader of a loaded backbone on one dataset. readout="letters" = forced choice among the option letters;
    readout="constrained" = generation held to the dataset's answer form (core.constrained; unfenced reads only).
    hooks=True installs the mask hooks the dense fenced path and every non-plain read geometry need; remove them
    with reader.hooks.remove() when done."""
    if runtime.spec is None:
        raise ValueError("make_reader needs the runtime's BackboneSpec (load it with core.backbones.base.load_runtime)")
    if readout not in READOUTS:
        raise ValueError(f"readout must be one of {READOUTS}, got {readout!r}")
    model, tokenizer = runtime.model, runtime.tokenizer
    return Reader(model=model, base_model=model, tokenizer=tokenizer, processor=runtime.processor, bspec=runtime.spec,
                  spec=spec, sid=bb.special_ids(runtime.spec, tokenizer),
                  hooks=FenceHooks(get_layers(model)).install() if hooks else None,
                  readout=letter_readout(tokenizer) if readout == "letters" else None, max_new=max_new,
                  eos_id=int(tokenizer.eos_token_id), stop_fn=spec.stop_decoding, device=runtime.device,
                  constrained=ConstrainedDecoder(tokenizer) if readout == "constrained" else None)


def oracle_keep(sample: Sample) -> List[bool]:
    """The oracle gate: keep exactly the sample's evidence frames (never a reported model-gate row)."""
    if sample.evidence is None:
        raise SkipRow("gate_skip")
    return [t in sample.evidence for t in range(sample.n_frames)]


def scan(reader: Reader, sample: Sample, keep: Keep, *, layout: str = "question-first",
         capture_layers: Sequence[int] = (), chunk_tokens: int = 16000) -> FastResult:
    """The fenced scan alone (batched path, nothing decoded): every frame in its own block behind the shared
    prefix. Returns the gate's decision per frame (.keep; `keep` is a list or a gate callable that reads the slot
    states of `capture_layers`), the slot states and the tokens of one block."""
    return fenced_forward(reader.bspec, reader.model, reader.base_model, reader.processor, list(sample.frame_paths),
                          reader.spec.question_text(sample), layout=layout, system_prompt=reader.spec.system_prompt,
                          keep=keep, capture_layers=capture_layers, decode=False, chunk_tokens=chunk_tokens)


def unfenced_answer(reader: Reader, enc: Dict[str, Any], sample: Sample) -> Tuple[str, Optional[torch.Tensor]]:
    """(text, first logits) of the plain dense read: generated_text, or one forward under the letter readout."""
    try:
        if reader.readout is not None:
            return "", first_logits_dense(reader, enc)
        return generated_text(reader, enc, sample), None
    except torch.cuda.OutOfMemoryError:              # the longest unfenced prompts (evidence-only clips, ~55 K tokens)
        torch.cuda.empty_cache()
        n_tokens = int(enc["input_ids"].shape[1])
        raise SkipRow("too_long", f"CUDA OOM at {n_tokens} tokens ({sample.n_frames} frames)") from None


def fenced_answer(reader: Reader, enc: Dict[str, Any], layout: str, n_frames: int,
                  keep: Optional[Sequence[bool]]) -> Tuple[str, Optional[torch.Tensor]]:
    """(text, first logits) of the dense fenced read: the whole prompt in one forward per decoded token, the block
    mask injected by reader.hooks, `keep` hiding blocks from the tail."""
    if reader.hooks is None:
        raise ValueError("the dense fenced read needs the mask hooks: make_reader(..., hooks=True)")
    refuse_constrained(reader, "the dense fenced read")
    bspec = reader.bspec
    try:
        blocks, fin = bb.blocks(bspec, enc["input_ids"][0].cpu(), reader.sid, layout)
    except ValueError:
        raise SkipRow("layout_skip") from None
    if len(blocks) != n_frames:
        raise SkipRow("layout_skip")

    def setup(cur: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        return bb.fenced_setup(bspec, reader.base_model, cur, blocks, fin, keep)

    if reader.readout is not None:
        return "", first_logits_fenced(reader, enc, setup)
    text = greedy_decode(reader.model, reader.hooks, enc, setup, tokenizer=reader.tokenizer, max_new=reader.max_new,
                         eos_id=reader.eos_id, stop_fn=reader.stop_fn, passthrough_keys=bspec.passthrough_keys)
    return text, None


def dense_read(reader: Reader, sample: Sample, arm: Arm, max_seq_tokens: int) -> PassResult:
    """One pass over the whole prompt in one sequence: unfenced, or fenced with the arm's oracle."""
    spec = reader.spec
    frames = spec.frames(sample)
    messages = build_messages(frames, spec.question_text(sample), layout=arm.layout, system_prompt=spec.system_prompt)
    enc = bb.encode(reader.bspec, reader.processor, messages, reader.device)
    n_tokens = int(enc["input_ids"].shape[1])
    if arm.fence and n_tokens > max_seq_tokens:
        raise SkipRow("too_long")
    keep = oracle_keep(sample) if arm.gate == "oracle" else None
    with torch.inference_mode():
        if arm.fence:
            raw, first_logits = fenced_answer(reader, enc, arm.layout, len(frames), keep)
        else:
            raw, first_logits = unfenced_answer(reader, enc, sample)
    return PassResult(raw, first_logits, n_tokens, gate_keep=keep, read_keep=keep)


def batched_read(reader: Reader, sample: Sample, arm: Arm, keep: Keep, capture_layers: Sequence[int],
                 chunk_tokens: int, max_seq_tokens: int) -> PassResult:
    """One pass on the batched fenced path: the blocks are encoded per frame, the read sees prefix + kept blocks."""
    refuse_constrained(reader, "the batched fenced read")
    if keep is None and arm.gate == "oracle":
        keep = oracle_keep(sample)
    try:
        found = fenced_forward(reader.bspec, reader.model, reader.base_model, reader.processor,
                               list(sample.frame_paths), reader.spec.question_text(sample), layout=arm.layout,
                               system_prompt=reader.spec.system_prompt, keep=keep, capture_layers=capture_layers,
                               decode=True, max_new=reader.max_new, stop_fn=reader.stop_fn, chunk_tokens=chunk_tokens,
                               max_read_tokens=max_seq_tokens)
    except ValueError as exc:
        if "read too long" in str(exc):
            raise SkipRow("too_long") from None
        raise SkipRow("layout_skip", str(exc)) from None
    gate_keep = None if keep is None else found.keep
    return PassResult(found.text, found.first_logits, found.tokens_read, gate_keep=gate_keep, read_keep=gate_keep,
                      tokens_per_frame=found.tokens_block)


def one_pass(reader: Reader, sample: Sample, arm: Arm, keep: Keep = None, *, fast: bool = False,
             capture_layers: Sequence[int] = (), chunk_tokens: int = 16000,
             max_seq_tokens: int = 24000) -> PassResult:
    """The answer from ONE pass under `arm` (core.prompt.ARMS: layout, fence, gate). arm.gate == "oracle" hides the
    blocks the sample's evidence labels do not name; `keep` (batched path only) replaces the oracle with a list or
    with a fitted gate that reads the slot states of `capture_layers`. fast=True is the batched fenced path
    (core.fastpath), otherwise one dense sequence. Raises SkipRow for a row the path cannot read."""
    if arm.gate == "oracle" and not arm.fence:
        raise ValueError("the oracle gate hides blocks: the arm must be fenced")
    if fast:
        if not arm.fence:
            raise ValueError("fast=True is the batched FENCED path; it needs a fenced arm")
        return batched_read(reader, sample, arm, keep, capture_layers, chunk_tokens, max_seq_tokens)
    if keep is not None:
        raise ValueError("a keep list / gate callable runs on the batched path only (fast=True)")
    return dense_read(reader, sample, arm, max_seq_tokens)


def two_pass(reader: Reader, sample: Sample, keep: Keep = None, geometry: ReadGeometry = ReadGeometry(), *,
             merge_runs: bool = False, layout: str = "question-first", capture_layers: Sequence[int] = (),
             chunk_tokens: int = 16000) -> PassResult:
    """THE METHOD: the fenced scan decides which frames to keep and stops; the kept frames, in time order, are then
    read unfenced in the official layout (`geometry` = the read's ablations). keep=None is the oracle (the sample's
    evidence labels); a fitted gate reads the slot states of `capture_layers`. merge_runs reads one kept frame per
    NEEDLE_DUR window of video time. Raises SkipRow for a row the scan or the read cannot lay out."""
    if keep is None:
        keep = oracle_keep(sample)
    try:
        found = scan(reader, sample, keep, layout=layout, capture_layers=capture_layers, chunk_tokens=chunk_tokens)
    except ValueError as exc:
        raise SkipRow("layout_skip", str(exc)) from None
    read_keep = merge_kept_runs(found.keep, sample.meta["times"]) if merge_runs else found.keep
    try:
        raw, first_logits, n_tokens = read(reader, kept_sample(sample, read_keep), geometry)
    except ValueError as exc:                        # original positions: frame blocks the index map refuses
        raise SkipRow("layout_skip", str(exc)) from None
    return PassResult(raw, first_logits, n_tokens, gate_keep=found.keep, read_keep=read_keep,
                      tokens_per_frame=found.tokens_block)
