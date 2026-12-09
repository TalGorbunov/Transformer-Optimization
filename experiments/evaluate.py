#!/usr/bin/env python3
"""Evaluate the frozen model on one split of one dataset: the dataset's
official prompt and parser, native-resolution frames, exact match / MCQ accuracy per task.

Dataset and backbone are registry names (core.data.DATASETS, core.backbones.BACKBONES);
the defaults reproduce the pre-seam behaviour: official MMReD on Qwen2.5-VL-7B.

Faithful protocol on MMReD: core.prompt.SYSTEM_PROMPT as the
system turn; the user turn = the frames and the bare question (layout paper = frames then
question, question-first = their --prefix_question order = THE method's layout, replica = the
S1-S11 layout); greedy decode; core.prompt.parse_answer / exact_match; per-qtype EM with
bootstrap CIs; numeric qtypes also split by answer <= 16 / > 16 (the spec's report_extras).

--fence puts every frame in its own attention block with a per-block position reset
(core.fence via core.backbones); --gate oracle additionally hides every non-evidence block from
the tail (the Sample's evidence labels; NEVER used for a reported model-gate row). --arm names a
(layout, fence, gate) triple from core.prompt.ARMS instead of the three flags.

UNIT baseline (plan 2026-10-06; unfenced, the model's own answer): --no-frames = regime T (the
question alone); --unit <frame|clip3_d1|clip5_d1|clip5_d2|clip9_d2> = regime E (ONLY the evidence
units, no fillers, the official layout; video datasets read units_native/, MMReD keeps the
evidence frames of the config split; accuracy also by k); --res lo|hi = the backbone's own named
resolution mode (spec.res_modes). Run dirs carry _T / _E-<unit> and _res<mode>.

--two-pass is THE METHOD's read (plan 2026-10-11, cell 8): the fenced scan (--fast, --arm gated, the oracle
or a --gate-npz gate) decides which frames to keep and stops; the kept frames, in time order, are then read
unfenced in the official layout (frames, then the question) — regime E on the gate's frames. eval.csv keeps
the kept indices (`kept`) so the read can be re-run without the scan. --two-pass-positions original (variant 2,
2026-10-12) keeps every token of that read at the position it had in the full N-frame prompt (dropped frames leave
gaps; the question keeps its distance from the frames) instead of packing the kept frames; run dirs carry
_twopass_original. The read's geometry is three flags (2026-10-13 ablations): --two-pass-positions (packed | original |
reset = block 0's positions for every kept block | packed-far-question | spread-adjacent-question), --two-pass-mask
(causal | fenced = the kept frames cannot see each other) and --two-pass-captions (none | timestamps = a fixed-width
"<0012.3 seconds>" text before each frame, which travels with its frame under the fence and the reset; an ablation
layout, not the paper's prompt); run dirs carry _twopass[_<positions>][_fenced][_ts]. --merge-kept-runs (2026-10-13)
collapses the kept frames to one per NEEDLE_DUR window of video time
(the frame nearest the window's centre): on the official grid at 6 fps a 1 s needle covers 6-7 sampled frames and the
read would count frames, not needles; run dirs carry _merged, eval.csv column n_read = frames read. --readout letters
is a forced choice
among the option letters at the first answer token (their logits; no generation, no parsing; MCQ datasets
only): the readout for backbones that answer in prose (InternVL3.5 on VNBench, 2026-10-11). On the batched
path the same forward gives both readouts (`raw` = the generated text, `pred` = the letter). Run dirs carry
_twopass / _letters.

Anchors (run dirs under outputs/scaleup/ and outputs/diag/; the Four Walls page, docs/FOUR_WALLS_2026-10-20.md):
  MMReD seq_len_8 test, --arm plain (the P column)                         -> 618/1200 = 0.515 (jobs 156676, 159293)
  VNBench planted N=64, --arm gated --fast --two-pass (oracle, O)            -> 0.877; with --gate-npz gate_L20_fit{B,A}.npz
                      on the held-out fold (G)                              -> 0.866; plain dense read (P) 0.717
  MMReD seq_len_8 test, two-pass oracle / --gate-npz gate_L20_seq16train.npz -> 0.63 / 0.56 overall (231593 / 231609)
The one-time port checks against the pre-rewrite numbers (arm-a 0.533, p2 45/33/15) run only from legacy/v2.

Outputs (run dir): config.json, eval.csv (one row per sample), summary.csv, report.txt.
Usage:
  python experiments/evaluate.py --config seq_len_8 --split test --arm plain --limit 20 --output outputs/_scratch/eval
  python experiments/evaluate.py --dataset vnbench --protocol planted --n-frames 64 --arm gated --fast --two-pass \
      --gate-npz outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/fits/gate_L20_fitB.npz --output ...
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.backbones import BACKBONES, DEFAULT_BACKBONE, get_backbone  # noqa: E402
from core.backbones import base as bb  # noqa: E402
from core.backbones.runtime import get_layers  # noqa: E402
from core.data import DATASETS, DEFAULT_DATASET, get_dataset, stratified_order  # noqa: E402
from core.data.videoqa import UNIT_OFFSETS  # noqa: E402
from core.fastpath import fenced_forward  # noqa: E402
from core.fence import FenceHooks, greedy_decode  # noqa: E402
from core.method import (CAPTION_MODES, MASK_MODES, POSITION_MODES, ReadGeometry, Reader, answer_of,  # noqa: E402
                         first_logits_dense, first_logits_fenced, kept_indices, kept_sample, letter_readout,
                         load_gate, load_kept_sets, merge_kept_runs, option_letters, two_pass_read)
from core.metrics import bootstrap_ci  # noqa: E402
from core.prompt import ARMS, LAYOUTS, build_messages  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DEFAULT_DATASET, choices=sorted(DATASETS))
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE, choices=sorted(BACKBONES))
    ap.add_argument("--data-root", type=Path, default=None, help="default: the dataset's data/ symlink")
    ap.add_argument("--config", default=None, help="MMReD config (seq_len_<N>); or use --n-frames")
    ap.add_argument("--protocol", default=None, help="frame protocol for --n-frames (default: the dataset's first)")
    ap.add_argument("--n-frames", type=int, default=None, help="N; with --protocol names the split via the dataset spec")
    ap.add_argument("--split", default="test")
    ap.add_argument("--qtypes", nargs="+", default=None, help="default: all of the dataset's task types")
    ap.add_argument("--qids-file", type=Path, default=None, help="one qid per line; pins the rows and their order")
    ap.add_argument("--limit", type=int, default=0, help="rows after stratified_order (class-interleaved)")
    ap.add_argument("--limit-per-qtype", type=int, default=0, help="rows per qtype in JSON order (legacy semantics)")
    ap.add_argument("--per-qtype", type=int, default=0, help="rows per qtype after a per-qtype stratified_order (the S1-S3 row budget)")
    ap.add_argument("--arm", choices=sorted(ARMS), default=None, help="(layout, fence, gate) triple; replaces the three flags")
    ap.add_argument("--layout", choices=LAYOUTS, default=None, help="default: paper (frames, then the question)")
    ap.add_argument("--fence", action="store_true", help="every frame in its own block, per-block position reset")
    ap.add_argument("--gate", choices=["none", "oracle"], default=None)
    ap.add_argument("--gate-npz", type=Path, default=None, help="a fitted gate (gate_fit.py --save-gate: layer in legacy numbering, mu, sd, w, b) replaces the arm's oracle on the batched path (--fast): run dir column n_evid = blocks kept, gate_fp / gate_fn vs the labels")
    ap.add_argument("--two-pass", action="store_true",
                    help="THE METHOD's read: the fenced gated scan (--fast --arm gated [--gate-npz]) decides the kept "
                         "frames, then they are read unfenced in the official layout; eval.csv column kept = their indices")
    ap.add_argument("--two-pass-positions", choices=POSITION_MODES, default="packed",
                    help="packed = the kept frames as a k-frame prompt; original = every token at the position it had in "
                         "the full N-frame prompt (variant 2); reset = block 0's positions for every kept block; "
                         "packed-far-question / spread-adjacent-question = the two halves of 'original'")
    ap.add_argument("--two-pass-mask", choices=MASK_MODES, default="causal",
                    help="fenced = the kept frames cannot attend each other (block-diagonal), the question sees all")
    ap.add_argument("--two-pass-captions", choices=CAPTION_MODES, default="none",
                    help="timestamps = a fixed-width '<0012.3 seconds>' text before each kept frame (ablation layout)")
    ap.add_argument("--merge-kept-runs", action="store_true",
                    help="two-pass: read one kept frame per NEEDLE_DUR window of video time (a dense grid samples a "
                         "1 s needle several times); eval.csv n_read = frames read, n_evid stays the gate's count")
    ap.add_argument("--kept-from", nargs="+", type=Path, default=None,
                    help="two-pass without a scan: re-read the kept sets of finished two-pass runs (their eval.csv `kept` "
                         "column, rows matched by qid) with THIS backbone; rows absent from the files are skipped")
    ap.add_argument("--readout", choices=("generate", "letters"), default="generate",
                    help="letters = forced choice among the option letters at the first answer token "
                         "(their logits; no parsing; MCQ datasets only)")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--max-seq-tokens", type=int, default=24000, help="refuse the dense fenced path above this")
    ap.add_argument("--fast", action="store_true", help="fenced arms through the batched path (core.fastpath): no mask, "
                    "per-frame encoding, the read sees prefix + kept blocks only")
    ap.add_argument("--chunk-tokens", type=int, default=16000, help="--fast: tokens per batch of blocks")
    ap.add_argument("--frame-set", default=None, help="video datasets: stored frames to read (native | 512); default = the spec's")
    ap.add_argument("--max-pixels", type=int, default=0, help="processor's own bound on pixels per frame (0 = its default)")
    ap.add_argument("--res", choices=("lo", "hi"), default=None, help="UNIT baseline: the backbone's named resolution mode (replaces --max-pixels)")
    ap.add_argument("--unit", choices=sorted(UNIT_OFFSETS), default=None,
                    help="UNIT baseline, regime E: only the evidence units, read at this unit (video: names the split; MMReD: 'frame' on --config)")
    ap.add_argument("--no-frames", action="store_true", help="UNIT baseline, regime T: the question alone, no image")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None, help="HF id / path overriding the backbone spec's model_id")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    # ---- dataset + backbone
    spec = get_dataset(args.dataset)
    if args.frame_set is not None:
        if not hasattr(spec, "frame_set"):
            raise SystemExit(f"{spec.name} has one frame set; --frame-set does not apply")
        spec.frame_set = args.frame_set
    bspec = get_backbone(args.backbone)
    if args.model:
        bspec = replace(bspec, model_id=str(args.model))
    data_root = args.data_root or Path(spec.default_root)
    if args.qtypes:
        unknown = sorted(set(args.qtypes) - set(spec.qtypes))
        if unknown:
            raise SystemExit(f"unknown qtypes for {spec.name}: {unknown}; known: {list(spec.qtypes)}")
    if args.no_frames and (args.unit is not None or args.fast or args.fence or args.gate not in (None, "none")):
        raise SystemExit("--no-frames is the unfenced text-only regime; no --unit/--fast/--fence/--gate")
    if args.unit is not None and (args.fast or args.fence or args.gate not in (None, "none")):
        raise SystemExit("--unit is the unfenced evidence-only regime; no --fast/--fence/--gate")
    if args.res and args.max_pixels:
        raise SystemExit("give --res or --max-pixels, not both")
    if args.unit is not None and "evidence" in spec.protocols:
        if args.config is not None or args.n_frames is not None or args.protocol is not None:
            raise SystemExit("--unit on a video dataset names the split itself; drop --config/--protocol/--n-frames")
        split_name = spec.split_name("evidence", args.unit, args.split)
    elif args.config is not None:
        if spec.name != "mmred":
            raise SystemExit("--config is MMReD's config name; other datasets take --protocol/--n-frames")
        if args.n_frames is not None:
            raise SystemExit("give --config or --n-frames, not both")
        split_name = f"{args.config}_{args.split}"
    elif args.n_frames is not None:
        split_name = spec.split_name(args.protocol or spec.protocols[0], args.n_frames, args.split)
    else:
        raise SystemExit("one of --config (MMReD) or --n-frames [--protocol] is required")

    # ---- resolve the eval contract
    if args.arm is not None:
        if args.layout is not None or args.fence or args.gate is not None:
            raise SystemExit("--arm replaces --layout/--fence/--gate; do not combine")
        arm = ARMS[args.arm]
        layout, fence, gate = arm.layout, arm.fence, arm.gate
    else:
        layout = args.layout or "paper"
        fence = bool(args.fence)
        gate = args.gate or "none"
    if gate == "oracle" and not fence:
        raise SystemExit("--gate oracle requires --fence (the gate hides blocks)")
    gate_fn, gate_layers = None, ()
    if args.gate_npz is not None:
        if not (fence and args.fast):
            raise SystemExit("--gate-npz needs a fenced arm on the batched path (--fast)")
        gate, (gate_fn, gate_layers) = "model", load_gate(args.gate_npz)
    if args.kept_from is not None and (not args.two_pass or args.fast or fence):
        raise SystemExit("--kept-from is a scan-free two-pass read: --two-pass --arm plain, no --fast")
    if args.two_pass and args.kept_from is None and not (args.fast and gate != "none"):
        raise SystemExit("--two-pass needs the batched fenced scan with a gate: --fast --arm gated [--gate-npz]")
    geometry = ReadGeometry(args.two_pass_positions, args.two_pass_mask, args.two_pass_captions)
    if not geometry.is_plain and not args.two_pass:
        raise SystemExit("--two-pass-positions / --two-pass-mask / --two-pass-captions shape the two-pass read: add --two-pass")
    if args.merge_kept_runs and not args.two_pass:
        raise SystemExit("--merge-kept-runs is a two-pass read: add --two-pass")
    if args.fast and not fence:
        raise SystemExit("--fast is the batched FENCED path; it needs a fenced arm")
    regime = "T" if args.no_frames else (f"E-{args.unit}" if args.unit else "")
    read = f"two-pass{geometry.tag or '/packed'}" if args.two_pass else "one-pass"
    kept_tag = "_kept-from" if args.kept_from is not None else ""
    twopass_tag = ("_twopass" + geometry.tag + ("_merged" if args.merge_kept_runs else "") + kept_tag) if args.two_pass else ""
    run_dir = args.output / (f"{time.strftime('%Y%m%d_%H%M%S')}_faithful{'_fast' if args.fast else ''}"
                             f"{'_mp' + str(args.max_pixels) if args.max_pixels else ''}"
                             f"{'_' + regime if regime else ''}{'_res' + args.res if args.res else ''}"
                             f"{twopass_tag}{'_letters' if args.readout == 'letters' else ''}")
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {**vars(args), "frame_set": getattr(spec, "frame_set", None), "dataset": spec.name, "backbone": bspec.name, "model_id": bspec.model_id, "split_name": split_name,
           "data_root": str(data_root), "layout": layout, "fence": fence, "gate": gate, "regime": regime or "full",
           "read": read}

    # ---- rows
    samples = spec.load(data_root, split_name, args.qtypes)
    if args.qids_file is not None:
        want = [ln.strip() for ln in args.qids_file.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
        by = {s.qid: s for s in samples}
        missing = [q for q in want if q not in by]
        strict = args.unit is None and not split_name.startswith(("planted_", "isolated_"))
        if missing and strict:
            raise SystemExit(f"{len(missing)} qids not in {split_name}: {missing[:5]}")
        if missing:   # evidence protocol: rows without units; planted / isolated: rows the protocol cannot build at this N
            print(f"[rows] {len(missing)} qids of {args.qids_file} are not in {split_name} (skipped)", flush=True)
            cfg["qids_missing"] = len(missing)
        samples = [by[q] for q in want if q in by]
    elif args.limit_per_qtype:
        seen: Dict[str, int] = {}
        keep_rows = []
        for s in samples:                                # file order: the legacy eval_frozen semantics
            if seen.get(s.qtype, 0) < args.limit_per_qtype:
                keep_rows.append(s)
                seen[s.qtype] = seen.get(s.qtype, 0) + 1
        samples = keep_rows
    elif args.per_qtype:
        keep_rows = []
        for qt in (args.qtypes or spec.qtypes):
            keep_rows += stratified_order([s for s in samples if s.qtype == qt], args.seed, key=spec.stratify_key)[: args.per_qtype]
        samples = keep_rows
    else:
        samples = stratified_order(samples, args.seed, key=spec.stratify_key)
        if args.limit:
            samples = samples[: args.limit]
    n_no_evidence = 0
    if args.unit is not None and "evidence" not in spec.protocols:     # MMReD: the config split reduced to its evidence frames
        if args.unit != "frame":
            raise SystemExit(f"{spec.name} has one unit (a frame); --unit frame")
        reduced = [spec.evidence_only(s) for s in samples]
        n_no_evidence = sum(1 for r in reduced if r is None)
        samples = [r for r in reduced if r is not None]
    if args.no_frames:
        samples = [replace(s, frame_paths=(), evidence=None, meta={**s.meta, "protocol": "text"}) for s in samples]
    cfg["rows_without_evidence"] = n_no_evidence
    if args.readout == "letters" and samples:
        option_letters(samples[0])                       # lettered choices are required; fail before the model loads
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    print(f"[rows] {len(samples)} from {spec.name}/{split_name} backbone={bspec.name} layout={layout} fence={fence} "
          f"gate={gate} regime={regime or 'full'} read={read} readout={args.readout} "
          f"load={getattr(spec, 'last_load', {}) or 'n/a'}", flush=True)

    # ---- model
    rt = bb.load_runtime(bspec)
    model, processor, tok = rt.model, rt.processor, rt.tokenizer
    base_model = model                                    # positions (get_rope_index) come from the HF model
    layers = get_layers(model)
    sid = bb.special_ids(bspec, tok)
    eos_id = int(tok.eos_token_id)
    readout = letter_readout(tok) if args.readout == "letters" else None
    bb.set_max_pixels(bspec, processor, args.max_pixels)
    res_kwargs = bb.set_resolution(bspec, processor, args.res)
    if res_kwargs:
        cfg["res_kwargs"] = res_kwargs
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
        print(f"[model] resolution mode {args.res}: {res_kwargs}", flush=True)
    needs_hooks = (fence and not args.fast) or (args.two_pass and not geometry.is_plain)
    hooks = FenceHooks(layers).install() if needs_hooks else None
    max_new = args.max_new_tokens
    stop_fn = spec.stop_decoding
    reader = Reader(model=model, base_model=base_model, tokenizer=tok, processor=processor, bspec=bspec, spec=spec,
                    sid=sid, hooks=hooks, readout=readout, max_new=max_new, eos_id=eos_id, stop_fn=stop_fn,
                    device=rt.device)

    # ---- loop
    records: List[Dict[str, Any]] = []
    preds: List[Optional[str]] = []
    used: List[Any] = []
    n_gold_mismatch = n_gate_skip = n_layout_skip = n_parse_fail = n_too_long = 0
    t0 = time.time()
    kept_sets = load_kept_sets(args.kept_from) if args.kept_from is not None else None
    for i, s in enumerate(samples):
        if not spec.verify(s):
            n_gold_mismatch += 1
        if kept_sets is not None:                        # --kept-from: this reader over a stored kept set, no scan
            if s.qid not in kept_sets:
                n_gate_skip += 1
                continue
            stored = kept_sets[s.qid]
            read_keep = [t in stored for t in range(s.n_frames)]
            raw, first_logits, n_tokens = two_pass_read(reader, kept_sample(s, read_keep), geometry)
            pred, margin = answer_of(readout, spec, s, raw, first_logits)
            ok = pred is not None
            correct = spec.match(pred, s)
            n_parse_fail += not ok
            used.append(s)
            preds.append(pred)
            labelled = s.evidence is not None
            records.append({"qid": s.qid, "qtype": s.qtype, "seq_len": s.n_frames, "atype": s.meta.get("atype", ""),
                            "gold": s.answer, "raw": raw[:160].replace("\n", "\\n"), "pred": "" if pred is None else pred,
                            "correct": int(correct), "parse_ok": int(ok), "letter_margin": margin,
                            "n_evid": len(stored), "kept": kept_indices(read_keep), "n_read": sum(read_keep),
                            "gate_fp": "" if not labelled else sum(t not in s.evidence for t in stored),
                            "gate_fn": "" if not labelled else sum(t not in stored for t in s.evidence),
                            "tokens": n_tokens, "k": s.meta.get("k", ""), "unit_eff": s.meta.get("unit_eff", "")})
            if (i + 1) % 25 == 0:
                acc = sum(x["correct"] for x in records) / max(1, len(records))
                print(f"  {i + 1}/{len(samples)} acc={acc:.3f} read {n_tokens} tok ({time.time() - t0:.0f}s)", flush=True)
            continue
        if args.fast:
            n = s.n_frames
            keep = None
            if gate == "oracle":
                if s.evidence is None:
                    n_gate_skip += 1
                    continue
                keep = [t in s.evidence for t in range(n)]
            elif gate == "model":
                keep = gate_fn
            try:
                r = fenced_forward(bspec, model, base_model, processor, list(s.frame_paths), spec.question_text(s),
                                   layout=layout, system_prompt=spec.system_prompt, keep=keep,
                                   capture_layers=gate_layers, decode=not args.two_pass, max_new=max_new,
                                   stop_fn=stop_fn, chunk_tokens=args.chunk_tokens, max_read_tokens=args.max_seq_tokens)
            except ValueError as exc:
                if "read too long" in str(exc):
                    n_too_long += 1
                    continue
                n_layout_skip += 1
                print(f"  [skip] {s.qid}: {exc}", flush=True)
                continue
            raw, first_logits, n_tokens = r.text, r.first_logits, r.tokens_read
            read_keep = r.keep
            if args.two_pass:                            # the scan only decided; the kept frames are read unfenced
                if args.merge_kept_runs:
                    read_keep = merge_kept_runs(r.keep, s.meta["times"])
                try:
                    raw, first_logits, n_tokens = two_pass_read(reader, kept_sample(s, read_keep), geometry)
                except ValueError as exc:                # original positions: frame blocks the index map refuses
                    n_layout_skip += 1
                    print(f"  [skip] {s.qid}: {exc}", flush=True)
                    continue
            pred, margin = answer_of(readout, spec, s, raw, first_logits)
            ok = pred is not None
            correct = spec.match(pred, s)
            n_parse_fail += not ok
            used.append(s)
            preds.append(pred)
            records.append({"qid": s.qid, "qtype": s.qtype, "seq_len": s.n_frames, "atype": s.meta.get("atype", ""),
                            "gold": s.answer, "raw": raw[:160].replace("\n", "\\n"), "pred": "" if pred is None else pred,
                            "correct": int(correct), "parse_ok": int(ok), "letter_margin": margin,
                            "n_evid": "" if keep is None else sum(r.keep),
                            "kept": "" if keep is None else kept_indices(read_keep),
                            "n_read": "" if keep is None else sum(read_keep),
                            "gate_fp": "" if not (gate == "model" and s.evidence is not None) else sum(k and t not in s.evidence for t, k in enumerate(r.keep)),
                            "gate_fn": "" if not (gate == "model" and s.evidence is not None) else sum((not k) and t in s.evidence for t, k in enumerate(r.keep)),
                            "read_fp": "" if not (gate == "model" and s.evidence is not None) else sum(k and t not in s.evidence for t, k in enumerate(read_keep)),
                            "read_fn": "" if not (gate == "model" and s.evidence is not None) else sum((not k) and t in s.evidence for t, k in enumerate(read_keep)),
                            "tokens": n_tokens, "tokens_per_frame": r.tokens_block,
                            "k": s.meta.get("k", ""), "unit_eff": s.meta.get("unit_eff", "")})
            if (i + 1) % 25 == 0:
                acc = sum(x["correct"] for x in records) / max(1, len(records))
                print(f"  {i + 1}/{len(samples)} acc={acc:.3f} read {n_tokens} tok, {r.tokens_block}/frame ({time.time() - t0:.0f}s)", flush=True)
            continue
        fr = spec.frames(s)
        n = len(fr)
        msgs = build_messages(fr, spec.question_text(s), layout=layout, system_prompt=spec.system_prompt)
        enc = bb.encode(bspec, processor, msgs, rt.device)
        ids = enc["input_ids"]
        if fence and int(ids.shape[1]) > args.max_seq_tokens:
            n_too_long += 1
            continue
        keep = None
        if gate == "oracle":
            if s.evidence is None:
                n_gate_skip += 1
                continue
            keep = [t in s.evidence for t in range(n)]
        raw = ""
        first_logits = None
        with torch.inference_mode():
            if not fence:
                try:
                    if readout is not None:
                        first_logits = first_logits_dense(model, enc)
                    else:
                        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=eos_id)
                        raw = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
                except torch.cuda.OutOfMemoryError:          # the longest unfenced prompts (evidence-only clips, ~55 K tokens)
                    torch.cuda.empty_cache()
                    n_too_long += 1
                    print(f"  [skip] {s.qid}: CUDA OOM at {int(ids.shape[1])} tokens ({n} frames)", flush=True)
                    continue
            else:
                try:
                    blocks, fin = bb.blocks(bspec, ids[0].cpu(), sid, layout)
                except ValueError:
                    n_layout_skip += 1
                    continue
                if len(blocks) != n:
                    n_layout_skip += 1
                    continue
                setup = lambda cur: bb.fenced_setup(bspec, base_model, cur, blocks, fin, keep)  # noqa: E731
                if readout is not None:
                    first_logits = first_logits_fenced(model, hooks, enc, setup, bspec.passthrough_keys)
                else:
                    raw = greedy_decode(model, hooks, enc, setup, tokenizer=tok, max_new=max_new, eos_id=eos_id,
                                        stop_fn=stop_fn, passthrough_keys=bspec.passthrough_keys)
        # ---- parse + score
        pred, margin = answer_of(readout, spec, s, raw, first_logits)
        ok = pred is not None
        correct = spec.match(pred, s)
        n_parse_fail += not ok
        used.append(s)
        preds.append(pred)
        records.append({"qid": s.qid, "qtype": s.qtype, "seq_len": s.n_frames, "atype": s.meta.get("atype", ""),
                        "gold": s.answer, "raw": raw[:160].replace("\n", "\\n"), "pred": "" if pred is None else pred,
                        "correct": int(correct), "parse_ok": int(ok), "letter_margin": margin,
                        "n_evid": "" if keep is None else sum(keep), "kept": "" if keep is None else kept_indices(keep),
                        "tokens": int(ids.shape[1]), "tokens_per_frame": "",
                        "k": s.meta.get("k", ""), "unit_eff": s.meta.get("unit_eff", "")})
        if (i + 1) % 25 == 0:
            acc = sum(r["correct"] for r in records) / max(1, len(records))
            print(f"  {i + 1}/{len(samples)} acc={acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
    if hooks is not None:
        hooks.remove()

    # ---- summaries (from the recorded flags: the dataset's own rule)
    lines = []
    toks = [r["tokens"] for r in records if r.get("tokens") != ""]
    head = f"FAITHFUL dataset={spec.name} split={split_name} " \
           f"regime={regime or 'full'} res={args.res or 'default'} " \
           f"frames={getattr(spec, 'frame_set', 'native')} max_pixels={args.max_pixels or 'default'} path={'fast' if args.fast else 'dense'} " \
           f"tokens_mean={sum(toks) / max(1, len(toks)):.0f} " \
           f"backbone={bspec.name} layout={layout} fence={fence} gate={gate} read={read} readout={args.readout} " \
           f"n={len(records)} " \
           f"parse_fail={n_parse_fail} ({n_parse_fail / max(1, len(records)):.3f}) gold_mismatch={n_gold_mismatch} " \
           f"gate_skip={n_gate_skip} layout_skip={n_layout_skip} too_long={n_too_long} no_evidence={n_no_evidence}"
    lines.append(head)
    summary = [("group", "n", "correct", "acc", "ci_lo", "ci_hi")]
    if records:
        flags = [bool(r["correct"]) for r in records]
        lo, hi = bootstrap_ci(flags)
        lines.append(f"OVERALL acc {sum(flags)}/{len(flags)} = {sum(flags) / len(flags):.3f}  [{lo:.3f}, {hi:.3f}]")
        summary.append(("all", len(flags), sum(flags), f"{sum(flags) / len(flags):.4f}", f"{lo:.4f}", f"{hi:.4f}"))
        for q in sorted({r["qtype"] for r in records}):
            fl = [bool(r["correct"]) for r in records if r["qtype"] == q]
            lo, hi = bootstrap_ci(fl)
            lines.append(f"  {q}: {sum(fl)}/{len(fl)} = {sum(fl) / len(fl):.3f}")
            summary.append((q, len(fl), sum(fl), f"{sum(fl) / len(fl):.4f}", f"{lo:.4f}", f"{hi:.4f}"))
        gated = [r for r in records if r.get("gate_fp", "") != ""]
        if gated:
            exact = sum(r["gate_fp"] == 0 and r["gate_fn"] == 0 for r in gated)
            lines.append(f"  gate: exact set {exact}/{len(gated)} = {exact / len(gated):.3f}, mean fp {sum(r['gate_fp'] for r in gated) / len(gated):.2f}, "
                         f"mean fn {sum(r['gate_fn'] for r in gated) / len(gated):.2f}, kept {sum(r['n_evid'] for r in gated) / len(gated):.2f} blocks")
        for at in sorted({r["atype"] for r in records if r["atype"] != ""}):
            fl = [bool(r["correct"]) for r in records if r["atype"] == at]
            lines.append(f"  atype {at}: {sum(fl)}/{len(fl)} = {sum(fl) / len(fl):.3f}")
            summary.append((f"atype_{at}", len(fl), sum(fl), f"{sum(fl) / len(fl):.4f}", "", ""))
        for k, (acc, nk) in spec.report_extras(used, preds).items():
            lines.append(f"  {k}: n={nk} acc={acc:.3f}" if nk else f"  {k}: n=0")
            summary.append((k, nk, "", f"{acc:.4f}" if nk else "", "", ""))
    report = "\n".join(lines)
    (run_dir / "report.txt").write_text(report + "\n")
    with open(run_dir / "eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()) if records else ["qid"])
        w.writeheader()
        w.writerows(records)
    with open(run_dir / "summary.csv", "w", newline="") as f:
        csv.writer(f).writerows(summary)
    print(report)
    print("wrote", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
