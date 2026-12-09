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
gold; meta.json. One arm per invocation.
Anchors: fenced_qfirst on MMReD seq_len_8 train, 50 rows/qtype -> gate_fit L20 acc 0.975 / AUC 0.998 (D4);
VNBench planted N16 -> L20 0.989 / 0.999 held out by haystack (jobs 175646 + 175897).
Usage:
  python experiments/gate_capture.py --config seq_len_8 --split train --arm fenced_qfirst --limit 20 --output outputs/diag/gate/N8/fenced_qfirst
  python experiments/gate_capture.py --dataset herbench --protocol planted --n-frames 16 --arm fenced_qfirst --limit 50 --output ...
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.backbones import base as bb  # noqa: E402
from core.backbones.runtime import get_layers  # noqa: E402
from core.fastpath import fenced_forward  # noqa: E402
from core.fence import FENCED_SDPA, FenceHooks  # noqa: E402
from core.prompt import ARMS, build_messages  # noqa: E402
from experiments._common import (add_data_args, add_model_args, add_row_args, job_tag, load_model,  # noqa: E402
                                 new_run_dir, resolve_backbone, resolve_data, rows_of_qtype, write_config)

CAPTURE_ARMS = tuple(a for a in ARMS if ARMS[a].gate == "none")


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
    capture.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    data = resolve_data(args)
    spec, data_root, split_name = data.spec, data.data_root, data.split_name
    bspec = resolve_backbone(args)
    arm = ARMS[args.arm]
    layout, fenced = arm.layout, arm.fence
    if args.fast and not fenced:
        raise SystemExit("--fast is the batched FENCED path; choose a fenced arm")
    hs_layers = args.hs_layers or list(bspec.probe_layers)
    if not hs_layers:
        raise SystemExit(f"{bspec.name} has no probe_layers; pass --hs-layers")
    out = new_run_dir(args.output, job_tag())
    write_config(out, {**vars(args), "split_name": split_name, "hs_layers": hs_layers, "model_id": bspec.model_id})

    rt = load_model(bspec, max_pixels=args.max_pixels)
    model, processor, tok = rt.model, rt.processor, rt.tokenizer
    base_model = model
    layers = get_layers(model)
    sid = bb.special_ids(bspec, tok)
    capture_mods = [L - 1 for L in hs_layers]
    hooks = FenceHooks(layers, capture_layers=capture_mods)
    if not args.fast:
        hooks.install()

    X, qids, groups, qts, Ns, fidx, lab, golds = [], [], [], [], [], [], [], []
    totals = defaultdict(int)
    t0 = time.time()
    all_samples = spec.load(data_root, split_name, args.qtypes)
    if getattr(spec, "last_load", None):
        totals["load_skipped"] = sum(spec.last_load.get("skipped", {}).values())
    for qtype in (args.qtypes or spec.qtypes):
        rows = rows_of_qtype(all_samples, spec, qtype, args.seed, args.limit)
        n_done = 0
        for s in rows:
            if not spec.verify(s):
                totals["gold_mismatch"] += 1
                continue
            if s.evidence is None:
                totals["no_evidence_label"] += 1
                continue
            if args.fast:
                try:
                    r = fenced_forward(bspec, model, base_model, processor, list(s.frame_paths), spec.question_text(s),
                                       layout=layout, system_prompt=spec.system_prompt, capture_layers=capture_mods,
                                       decode=False, chunk_tokens=args.chunk_tokens)
                except ValueError as exc:
                    totals["layout_skip"] += 1
                    print(f"  [skip] {s.qid}: {exc}", flush=True)
                    continue
                NF = s.n_frames
                hs_fast = [r.slot_states[m].numpy().astype(np.float16) for m in capture_mods]      # each [NF, hidden]
                for t in range(NF):
                    X.append(np.stack([h[t] for h in hs_fast]))
                    qids.append(s.qid); groups.append(s.group); qts.append(qtype); Ns.append(NF); fidx.append(t)
                    lab.append(int(t in s.evidence)); golds.append(s.answer)
                totals["tokens_per_frame"] = r.tokens_block
                n_done += 1
                totals["rows"] += 1
                if totals["rows"] % 25 == 0:
                    print(f"  {totals['rows']} rows, {len(X)} frames, {r.tokens_block} tok/frame ({time.time() - t0:.0f}s)", flush=True)
                continue
            fr = spec.frames(s)
            NF = len(fr)
            msgs = build_messages(fr, spec.question_text(s), layout=layout, system_prompt=spec.system_prompt)
            enc = bb.encode(bspec, processor, msgs, rt.device)
            ids = enc["input_ids"][0].cpu()
            seq = int(ids.shape[0])
            if seq > args.max_seq_tokens:
                totals["too_long"] += 1
                continue
            try:
                blocks, fin = bb.blocks(bspec, ids, sid, layout)
            except ValueError:
                totals["layout_skip"] += 1
                continue
            if len(blocks) != NF:
                totals["layout_skip"] += 1
                continue
            slots = bb.slots(blocks, bspec)
            mask = pos = None
            cur = dict(enc)
            if fenced:
                mask, pos = bb.fenced_setup(bspec, base_model, enc, blocks, fin, None)
                cur.pop("attention_mask", None)
            hooks.hidden.clear()
            if mask is not None:
                hooks.set_mask(mask, rt.device)
            try:
                with torch.inference_mode(), (sdpa_kernel(FENCED_SDPA) if mask is not None else contextlib.nullcontext()):
                    model(**cur, position_ids=pos.to(rt.device) if pos is not None else None, use_cache=False)
            finally:
                hooks.clear_mask()
            hs = [hooks.hidden[m][0] for m in capture_mods]              # each [seq, hidden]
            for t in range(NF):
                X.append(np.stack([h[slots[t]].float().cpu().numpy().astype(np.float16) for h in hs]))
                qids.append(s.qid); groups.append(s.group); qts.append(qtype); Ns.append(NF); fidx.append(t)
                lab.append(int(t in s.evidence)); golds.append(s.answer)
            n_done += 1
            totals["rows"] += 1
            if totals["rows"] % 25 == 0:
                print(f"  {totals['rows']} rows, {len(X)} frames ({time.time() - t0:.0f}s)", flush=True)
        totals[f"rows_{qtype}"] = n_done
    hooks.remove()
    np.savez_compressed(out / "capture.npz", X=np.stack(X) if X else np.zeros((0, len(capture_mods), 1), np.float16),
                        qid=np.array(qids), group=np.array(groups), qtype=np.array(qts), N=np.array(Ns),
                        frame=np.array(fidx), is_evid=np.array(lab), gold=np.array(golds), layers=np.array(hs_layers))
    meta = {"arm": args.arm, "layout": layout, "fenced": fenced, "dataset": spec.name, "backbone": bspec.name,
            "split_name": split_name, "config": args.config, "protocol": args.protocol, "n_frames": args.n_frames,
            "split": args.split, "hs_layers": hs_layers, "frame_set": spec.frame_set,
            "max_pixels": args.max_pixels, "path": "fast" if args.fast else "dense", "frames": len(X), "pos_rate": float(np.mean(lab)) if lab else None,
            **totals}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1)); print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
