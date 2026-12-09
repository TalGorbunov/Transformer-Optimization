#!/usr/bin/env python3
"""D4 / SCALEUP S2: capture each frame's slot state (the last token of its block: Qwen's
<|vision_end|>) under one (layout x fence) arm so a CPU fit (experiments/gate_fit.py) can say
whether "this block holds an evidence frame" is linearly readable at the slot, per task and per
N — the per-block evidence classification that runs BEFORE the method on every dataset and
backbone (docs/SCALEUP_2026-09-23.md §5 S2; DIAG plan §2 D4 on MMReD).

Arms (core.prompt.ARMS, one forward each): plain = paper layout (images then question), no
fence; qfirst = question-first, no fence; fenced_qlast = paper layout + fence + posreset
(question-BLIND blocks); fenced_qfirst = question-first + fence + posreset (THE method's block:
the question is in the shared prefix). The gated arm is not a capture arm.
Labels = the Sample's evidence set (MMReD: core.mmred.evidence_frames; video: the planted /
uniform protocol labels, core.data.videoqa); rows whose evidence is unknown are skipped.
Layer numbers follow the legacy convention (hidden_states[L] = output of decoder module L-1);
the default is the backbone spec's probe_layers.
Output (run dir): capture.npz with X[n_frames_total, n_layers, hidden] float16, plus per-frame
arrays qid, group (held-out key: qid on MMReD, video_id on video), qtype, N, frame, is_evid,
gold; meta.json; rows.csv (one line per captured row, in capture order). One arm per invocation.
A walltime kill loses at most the row in flight (2026-12): every row is appended to rows.csv and its states to
states.f16 as it is captured, and --resume RUN_DIR continues from them; capture.npz is assembled at the end
(states.f16 is then removed).
Anchors: fenced_qfirst on MMReD seq_len_8 train, 50 rows/qtype -> gate_fit L20 acc 0.975 / AUC 0.998 (D4);
VNBench planted N16 -> L20 0.989 / 0.999 held out by haystack (jobs 175646 + 175897).
Usage:
  python experiments/gate_capture.py --config seq_len_8 --split train --arm fenced_qfirst --limit 20 --output outputs/diag/gate/N8/fenced_qfirst
  python experiments/gate_capture.py --dataset herbench --protocol planted --n-frames 16 --arm fenced_qfirst --limit 50 --output ...
  python experiments/gate_capture.py <the same flags, no --output> --resume <run dir>
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.backbones import BackboneSpec  # noqa: E402
from core.backbones import base as bb  # noqa: E402
from core.backbones.runtime import ModelRuntime, get_layers, text_config  # noqa: E402
from core.data import DatasetSpec, Sample  # noqa: E402
from core.fastpath import fenced_forward  # noqa: E402
from core.fence import FENCED_SDPA, FenceHooks  # noqa: E402
from core.method import SkipRow, kept_indices  # noqa: E402
from core.prompt import ARMS, Arm, build_messages  # noqa: E402
from experiments._common import (RowWriter, add_data_args, add_model_args, add_output_args, add_row_args,  # noqa: E402
                                 job_tag, load_model, open_run_dir, resolve_backbone, resolve_data, rows_of_qtype)

CAPTURE_ARMS = tuple(a for a in ARMS if ARMS[a].gate == "none")
ROWS_FILE = "rows.csv"                 # one line per captured row; with STATES_FILE, what --resume continues from
STATES_FILE = "states.f16"             # the rows' slot states [n_frames, n_layers, hidden] float16, appended per row
ROW_COLUMNS = ("qid", "group", "qtype", "gold", "n_frames", "evidence", "tokens_per_frame")
STATE_DTYPE = np.float16
PROGRESS_EVERY = 25                    # rows between two progress lines


@dataclass(frozen=True)
class Capture:
    """What one row's forward needs: the loaded model, the arm, and which decoder modules to read."""
    runtime: ModelRuntime
    backbone: BackboneSpec
    spec: DatasetSpec
    arm: Arm
    modules: Sequence[int]             # decoder module indices (legacy layer L = module L - 1)
    hooks: FenceHooks                  # dense path: installed, they capture the modules and inject the mask
    special_ids: Any
    fast: bool
    chunk_tokens: int
    max_seq_tokens: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(parser.add_argument_group("data"))
    add_model_args(parser.add_argument_group("backbone"))
    add_row_args(parser.add_argument_group("rows"), limit=50, limit_help="rows per qtype (class-interleaved order)")
    capture = parser.add_argument_group("capture")
    capture.add_argument("--arm", choices=CAPTURE_ARMS, required=True)
    capture.add_argument("--hs-layers", nargs="+", type=int, default=None,
                         help="legacy convention (1-based tuple index); default: the backbone's probe_layers")
    capture.add_argument("--max-seq-tokens", type=int, default=60000, help="dense path: skip longer prompts")
    capture.add_argument("--fast", action="store_true", help="fenced arms through the batched path (core.fastpath)")
    capture.add_argument("--chunk-tokens", type=int, default=16000, help="--fast: tokens per batch of blocks")
    add_output_args(parser.add_argument_group("run dir"))
    return parser


# ------------------------------------------------------------------ one row

def batched_states(capture: Capture, sample: Sample) -> Tuple[np.ndarray, int]:
    """([n_frames, n_layers, hidden] slot states, tokens per frame block) on the batched fenced path."""
    spec, model = capture.spec, capture.runtime.model
    try:
        found = fenced_forward(capture.backbone, model, model, capture.runtime.processor, list(sample.frame_paths),
                               spec.question_text(sample), layout=capture.arm.layout,
                               system_prompt=spec.system_prompt, capture_layers=capture.modules, decode=False,
                               chunk_tokens=capture.chunk_tokens)
    except ValueError as exc:
        raise SkipRow("layout_skip", str(exc)) from None
    per_layer = [found.slot_states[module].numpy().astype(STATE_DTYPE) for module in capture.modules]
    return np.stack(per_layer, axis=1), found.tokens_block


def dense_states(capture: Capture, sample: Sample) -> np.ndarray:
    """[n_frames, n_layers, hidden] slot states from one dense forward over the whole prompt (fenced or not)."""
    spec, backbone, runtime = capture.spec, capture.backbone, capture.runtime
    frames = spec.frames(sample)
    messages = build_messages(frames, spec.question_text(sample), layout=capture.arm.layout,
                              system_prompt=spec.system_prompt)
    enc = bb.encode(backbone, runtime.processor, messages, runtime.device)
    ids = enc["input_ids"][0].cpu()
    if int(ids.shape[0]) > capture.max_seq_tokens:
        raise SkipRow("too_long")
    try:
        blocks, fin = bb.blocks(backbone, ids, capture.special_ids, capture.arm.layout)
    except ValueError:
        raise SkipRow("layout_skip") from None
    if len(blocks) != len(frames):
        raise SkipRow("layout_skip")
    slots = bb.slots(blocks, backbone)
    mask = pos = None
    cur = dict(enc)
    if capture.arm.fence:
        mask, pos = bb.fenced_setup(backbone, runtime.model, enc, blocks, fin, None)
        cur.pop("attention_mask", None)
    hooks = capture.hooks
    hooks.hidden.clear()
    if mask is not None:
        hooks.set_mask(mask, runtime.device)
    try:
        with torch.inference_mode(), (sdpa_kernel(FENCED_SDPA) if mask is not None else contextlib.nullcontext()):
            runtime.model(**cur, position_ids=pos.to(runtime.device) if pos is not None else None, use_cache=False)
    finally:
        hooks.clear_mask()
    per_layer = [hooks.hidden[module][0] for module in capture.modules]              # each [seq, hidden]
    return np.stack([np.stack([hidden[slots[t]].float().cpu().numpy().astype(STATE_DTYPE) for hidden in per_layer])
                     for t in range(len(frames))])


def capture_row(capture: Capture, sample: Sample) -> Tuple[np.ndarray, Any]:
    """(the row's slot states, tokens per frame or "" on the dense path); SkipRow when the path cannot read it."""
    if capture.fast:
        return batched_states(capture, sample)
    return dense_states(capture, sample), ""


# ------------------------------------------------------------------ the durable store

def open_states(run_dir: Path, rows_done: Sequence[Dict[str, str]], frame_bytes: int) -> Any:
    """The states file opened for appending, cut back to the rows rows.csv knows (a kill between the two appends
    leaves one row's states without its line)."""
    path = run_dir / STATES_FILE
    expected = sum(int(row["n_frames"]) for row in rows_done) * frame_bytes
    present = path.stat().st_size if path.exists() else 0
    if present < expected:
        raise SystemExit(f"{path} holds {present} bytes, {run_dir / ROWS_FILE} names {expected}: cannot resume")
    if present > expected:
        os.truncate(path, expected)
    return open(path, "ab")


def append_row(states_file: Any, writer: RowWriter, sample: Sample, states: np.ndarray, tokens_per_frame: Any) -> None:
    """One captured row made durable: its states first, then its line (the line is what says the row is done)."""
    states_file.write(np.ascontiguousarray(states, dtype=STATE_DTYPE).tobytes())
    states_file.flush()
    os.fsync(states_file.fileno())
    evidence = kept_indices([t in sample.evidence for t in range(sample.n_frames)])
    writer.write({"qid": sample.qid, "group": sample.group, "qtype": sample.qtype, "gold": sample.answer,
                  "n_frames": sample.n_frames, "evidence": evidence, "tokens_per_frame": tokens_per_frame})


def assemble(run_dir: Path, n_layers: int, hs_layers: Sequence[int]) -> Tuple[int, List[int], List[Dict[str, str]]]:
    """Write capture.npz from rows.csv + the states file. Returns (frames, the per-frame labels, the rows)."""
    with open(run_dir / ROWS_FILE, newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("n_frames")]
    qids, groups, qtypes, counts, frame_index, labels, golds = [], [], [], [], [], [], []
    for row in rows:
        n_frames = int(row["n_frames"])
        evidence = {int(t) for t in row["evidence"].split()}
        for t in range(n_frames):
            qids.append(row["qid"])
            groups.append(row["group"])
            qtypes.append(row["qtype"])
            counts.append(n_frames)
            frame_index.append(t)
            labels.append(int(t in evidence))
            golds.append(row["gold"])
    if qids:
        states = np.fromfile(run_dir / STATES_FILE, dtype=STATE_DTYPE).reshape(len(qids), n_layers, -1)
    else:
        states = np.zeros((0, n_layers, 1), STATE_DTYPE)
    np.savez_compressed(run_dir / "capture.npz", X=states, qid=np.array(qids), group=np.array(groups),
                        qtype=np.array(qtypes), N=np.array(counts), frame=np.array(frame_index),
                        is_evid=np.array(labels), gold=np.array(golds), layers=np.array(hs_layers))
    return len(qids), labels, rows


# ------------------------------------------------------------------ the loop

def capture_rows(args: argparse.Namespace, capture: Capture, samples: Sequence[Sample], writer: RowWriter,
                 states_file: Any) -> Counter:
    """Per qtype, the first --limit rows of the class-interleaved order: verify, capture, store. Returns the
    counters of meta.json (rows, rows_<qtype>, and one per reason a row was left out)."""
    spec = capture.spec
    totals: Counter = Counter()
    done = writer.done_qids
    started = time.time()
    for qtype in (args.qtypes or spec.qtypes):
        captured = 0
        for sample in rows_of_qtype(samples, spec, qtype, args.seed, args.limit):
            if sample.qid not in done:
                if not spec.verify(sample):
                    totals["gold_mismatch"] += 1
                    continue
                if sample.evidence is None:
                    totals["no_evidence_label"] += 1
                    continue
                try:
                    states, tokens_per_frame = capture_row(capture, sample)
                except SkipRow as skip:
                    totals[skip.reason] += 1
                    if skip.detail:
                        print(f"  [skip] {sample.qid}: {skip.detail}", flush=True)
                    continue
                append_row(states_file, writer, sample, states, tokens_per_frame)
            captured += 1
            totals["rows"] += 1
            if totals["rows"] % PROGRESS_EVERY == 0:
                print(f"  {totals['rows']} rows ({time.time() - started:.0f}s)", flush=True)
        totals[f"rows_{qtype}"] = captured
    return totals


def main() -> int:
    args = build_parser().parse_args()
    data = resolve_data(args)
    spec = data.spec
    backbone = resolve_backbone(args)
    arm = ARMS[args.arm]
    if args.fast and not arm.fence:
        raise SystemExit("--fast is the batched FENCED path; choose a fenced arm")
    hs_layers = args.hs_layers or list(backbone.probe_layers)
    if not hs_layers:
        raise SystemExit(f"{backbone.name} has no probe_layers; pass --hs-layers")
    config = {**vars(args), "split_name": data.split_name, "hs_layers": hs_layers, "model_id": backbone.model_id}
    run_dir = open_run_dir(args, job_tag(), config)
    if (run_dir / "capture.npz").exists():
        raise SystemExit(f"{run_dir} is complete (capture.npz exists); nothing to resume")

    runtime = load_model(backbone, max_pixels=args.max_pixels)
    modules = [layer - 1 for layer in hs_layers]
    hooks = FenceHooks(get_layers(runtime.model), capture_layers=modules)
    if not args.fast:
        hooks.install()
    capture = Capture(runtime=runtime, backbone=backbone, spec=spec, arm=arm, modules=modules, hooks=hooks,
                      special_ids=bb.special_ids(backbone, runtime.tokenizer), fast=args.fast,
                      chunk_tokens=args.chunk_tokens, max_seq_tokens=args.max_seq_tokens)
    samples = spec.load(data.data_root, data.split_name, args.qtypes)
    writer = RowWriter(run_dir / ROWS_FILE, resume=args.resume is not None, empty_header=ROW_COLUMNS)
    frame_bytes = len(modules) * int(text_config(runtime.model).hidden_size) * np.dtype(STATE_DTYPE).itemsize
    with open_states(run_dir, writer.rows, frame_bytes) as states_file:
        totals = capture_rows(args, capture, samples, writer, states_file)
    writer.close()
    hooks.remove()

    n_frames, labels, rows = assemble(run_dir, len(modules), hs_layers)
    if getattr(spec, "last_load", None):
        totals["load_skipped"] = sum(spec.last_load.get("skipped", {}).values())
    per_frame = [row["tokens_per_frame"] for row in rows if row["tokens_per_frame"] != ""]
    if per_frame:
        totals["tokens_per_frame"] = int(per_frame[-1])
    meta = {"arm": args.arm, "layout": arm.layout, "fenced": arm.fence, "dataset": spec.name,
            "backbone": backbone.name, "split_name": data.split_name, "config": args.config,
            "protocol": args.protocol, "n_frames": args.n_frames, "split": args.split, "hs_layers": hs_layers,
            "frame_set": spec.frame_set, "max_pixels": args.max_pixels, "path": "fast" if args.fast else "dense",
            "frames": n_frames, "pos_rate": float(np.mean(labels)) if labels else None, **totals}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    (run_dir / STATES_FILE).unlink()
    print(json.dumps(meta, indent=1))
    print("wrote", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
