"""THE method's building blocks: the readouts, the kept-frame bookkeeping, the two-pass read and its geometry, and
the fitted gate. Moved verbatim from experiments/evaluate.py (2026-12, restructure step R4) so that the scripts and
the tests import the method from the package instead of from a script; frozen original:
legacy/v3/experiments/evaluate.py.

  readouts      LetterReadout, letter_readout, option_letters, answer_of
  kept frames   kept_sample, merge_kept_runs, kept_indices, load_kept_sets, original_index
  the read      Reader, ReadGeometry, ReadResult, two_pass_read (read_unfenced / read_with_geometry behind it),
                first_logits_dense, first_logits_fenced
  the gate      LinearGate, load_gate (the gate_fit --save-gate npz contract)

Pinned by tests/test_readout.py, tests/test_gate_model.py and the run-dir goldens of tests/test_evaluate_golden.py.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel

from .backbones import base as bb
from .data.base import Sample
from .data.videoqa import NEEDLE_DUR
from .fence import FENCED_SDPA, FenceHooks, Span, build_block_mask, greedy_decode, reset_positions
from .prompt import build_messages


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


def first_logits_dense(model: Any, enc: Dict[str, Any]) -> torch.Tensor:
    """Next-token logits at the prompt's last position: one unfenced forward, no decoding."""
    with torch.inference_mode():
        out = model(**enc, use_cache=False)
    return out.logits[0, -1].float().cpu()


SetupFn = Callable[[Dict[str, Any]], Tuple[torch.Tensor, torch.Tensor]]   # inputs -> (mask_2d, position_ids): greedy_decode's


def first_logits_fenced(model: Any, hooks: FenceHooks, enc: Dict[str, Any], setup_fn: SetupFn,
                        passthrough_keys: Sequence[str]) -> torch.Tensor:
    """Next-token logits at the prompt's last position under the fence: the first step of core.fence.greedy_decode
    (setup_fn builds mask + positions from the inputs, the hooks inject the mask) without the decoding loop."""
    ids = enc["input_ids"]
    cur: Dict[str, Any] = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    for key in passthrough_keys:
        if key in enc:
            cur[key] = enc[key]
    mask, pos = setup_fn(cur)
    cur.pop("attention_mask", None)
    hooks.set_mask(mask, ids.device)
    try:
        with torch.inference_mode(), sdpa_kernel(FENCED_SDPA):
            logits = model(**cur, position_ids=pos.to(ids.device), use_cache=False).logits
    finally:
        hooks.clear_mask()
    return logits[0, -1].float().cpu()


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


def read_unfenced(reader: Reader, sample: Sample) -> ReadResult:
    """The plain read of a sample's frames. Generation when the reader has no letter readout, else one forward for the
    letter logits (the text stays empty)."""
    enc = encode_read(reader, sample)
    n_tokens = int(enc["input_ids"].shape[1])
    if reader.readout is not None:
        return "", first_logits_dense(reader.model, enc), n_tokens
    with torch.inference_mode():
        gen = reader.model.generate(**enc, max_new_tokens=reader.max_new, do_sample=False, pad_token_id=reader.eos_id)
    return reader.tokenizer.decode(gen[0, n_tokens:], skip_special_tokens=True), None, n_tokens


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
        return "", first_logits_fenced(reader.model, reader.hooks, enc, setup, reader.bspec.passthrough_keys), n_tokens
    with torch.inference_mode():                 # greedy_decode builds no context of its own; without this, autograd
        raw = greedy_decode(reader.model, reader.hooks, enc, setup, tokenizer=reader.tokenizer,   # state piles up per row
                            max_new=reader.max_new, eos_id=reader.eos_id, stop_fn=reader.stop_fn,
                            passthrough_keys=reader.bspec.passthrough_keys)
    return raw, None, n_tokens


def two_pass_read(reader: Reader, sample: Sample, geometry: ReadGeometry) -> ReadResult:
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
