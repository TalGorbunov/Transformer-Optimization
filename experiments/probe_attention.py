#!/usr/bin/env python3
"""The attention photograph — DIAG cells D2 / D3 / D8 on official MMReD rows
(docs/DIAGNOSTICS_2026-09-22.md §2) and, since 2026-10-11, the share measurement on the video
datasets (VNBench planted rows; plan `docs/VNBENCH_2026-10-09.md`, "what next" item 2): at the
answer row, how much attention mass lands on the evidence frames, the non-evidence frames, and
everything else (prompt + sink), per head x layer, as N (and k) vary; plus the per-head
evidence-vs-non-evidence AUC (the "headscan" that found L24h20 on park data).

sdpa exposes no weights, so each row is recomputed from the tensors the sdpa kernel itself receives
(core.attention.AttentionRows: rotary-embedded q.k * scaling + the mask the layer got -> softmax;
per-row sum == 1 asserted), on any backbone of the registry whose decoder runs that kernel (until
2026-12 the row was rebuilt from q_proj / k_proj hooks with Qwen2.5-VL's M-RoPE: Qwen only).
The answer row = the position whose next token is the answer's first token: on MMReD the last
token of the teacher-forced prefix '{ "answer": "' (probe_hahn's `final` locus, the paper's system turn:
the D2/D3 protocol); on the MCQ video datasets the prompt's last token, where the letter comes
(their official prompt, core.data). Rows: --config (MMReD) or --protocol/--n-frames (video).

Arms: plain (paper layout, images then question, plain causal), qfirst (question-first, plain
causal), fenced (question-first + fence + posreset), gated (fenced + oracle gate on the evidence
frames). The sharpening knobs of the D3 cells run only from legacy/v2. Evidence labels come from the
dataset (MMReD: core.mmred.evidence_frames; video: the protocol's labels), never from the model;
rows without labels are skipped. --k-list fills --limit rows per stratum: the gold on MMReD's numeric
qtypes, the needle count k on video rows (the dataset's `stratum`). The answer row, the answer vocabulary
and the default qtypes are the dataset's too (core.data.DatasetSpec.answer_prefix / answer_labels /
probe_qtypes), so the script names no dataset. --res lo|hi is the backbone's named resolution mode, as in
evaluate.py; InternVL needs --res lo for one tile (256 tokens) per frame: left unset, its processor tiles every
frame (3 to 13 tiles on VNBench; job 346248 lost most rows of N >= 32 to --max-seq-tokens that way).

Anchor: VNBench planted, plain, L20 needle mass 0.030 -> 0.005 (N = 8 -> 128), filler 0.032 -> 0.091, prompt + sink
0.90-0.94 (job 177467, s5_photo/SHARE_LAW.md e^s = 1.94); gated fence filler mass 0 (177538).
Twin: legacy/v1/scripts/sparse/probe_attn_photo.py (+ selfgate/probe_headscan.py). Legacy
layer numbers there were decoder module indices too (--layers 12,16,20,24,27).
Outputs (run dir): mass.csv, block_mass.csv, samples.csv (first-token margin/accuracy), auc.json,
report.txt, config.json.
Usage:
  python experiments/probe_attention.py --config seq_len_32 --qtypes steps_in_room --arm qfirst \\
      --k-list 2 4 8 --limit 30 --output outputs/diag/photo/steps_in_room/qfirst/N32
  python experiments/probe_attention.py --dataset vnbench --protocol planted --n-frames 64 --arm plain \\
      --max-pixels 151200 --limit 20 --output outputs/scaleup/vnbench/qwen2.5-vl-7b/s5_photo/planted_N64/plain
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.attention import AttentionRows  # noqa: E402
from core.backbones import base as bb  # noqa: E402
from core.backbones.runtime import get_layers  # noqa: E402
from core.data import stratified_order  # noqa: E402
from core.method import dense_forward, make_reader  # noqa: E402
from experiments._common import (DataSelection, add_data_args, add_model_args, add_row_args, job_tag,  # noqa: E402
                                 load_model, new_run_dir, resolve_backbone, resolve_data, rows_per_stratum,
                                 write_config)
from experiments._diag_common import (ProbeItem, block_masses, encode_item, margin_of, probe_item,  # noqa: E402
                                      rank_auc)

ARMS = ("plain", "qfirst", "fenced", "gated")
HeadKey = Tuple[int, int]                   # (decoder module, head)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(ap.add_argument_group("data"), frame_set=False)
    add_model_args(ap.add_argument_group("backbone"), resolution=True)
    rows = ap.add_argument_group("rows (--qtypes default: steps_in_room on MMReD, every task on video)")
    add_row_args(rows, limit=30, limit_help="rows per stratum (or per qtype when no --k-list)")
    rows.add_argument("--k-list", nargs="*", type=int, default=None,
                      help="strata filled with --limit rows each (MMReD count qtypes: the gold; video: needle count)")
    photo = ap.add_argument_group("photograph")
    photo.add_argument("--arm", choices=ARMS, required=True)
    photo.add_argument("--layers", nargs="+", type=int, default=[12, 16, 20, 24, 27],
                       help="decoder module indices (0-based)")
    photo.add_argument("--max-seq-tokens", type=int, default=60000)
    photo.add_argument("--no-block-csv", action="store_true", help="skip block_mass.csv (large at N=128)")
    photo.add_argument("--output", type=Path, required=True)
    return ap


def photo_items(args: argparse.Namespace, data: DataSelection, tokenizer: Any,
                totals: Dict[str, int]) -> Iterator[ProbeItem]:
    """The rows to photograph: per qtype, the dataset's class-interleaved order, --limit rows or --limit per
    --k-list stratum (experiments._common.rows_per_stratum: rows whose recomputed gold differs or that carry no
    evidence labels are counted in `totals` and left out), each as a ProbeItem (the dataset's own prompt, answer
    prefix and answer vocabulary)."""
    spec = data.spec
    samples = spec.load(data.data_root, data.split_name, args.qtypes)
    for qtype in args.qtypes:
        rows = stratified_order([s for s in samples if s.qtype == qtype], args.seed, key=spec.stratify_key)
        n_done = 0
        for sample in rows_per_stratum(rows, spec, args.k_list, args.limit, totals):
            yield probe_item(spec, sample, tokenizer)
            n_done += 1
        totals[f"samples_{qtype}"] = n_done


def write_masses(item: ProbeItem, rows: AttentionRows, blocks: Sequence[Tuple[int, int]], mass_writer: Any,
                 block_writer: Optional[Any], auc_pos: Dict[HeadKey, List[float]],
                 auc_neg: Dict[HeadKey, List[float]]) -> None:
    """One photographed row: per layer and head, the answer row's mass on evidence frames, on the other frames and
    on everything else -> mass.csv; the per-frame masses -> block_mass.csv (block_writer None skips it) and the
    headscan's positive / negative lists."""
    n_frames, k = len(item.frames), item.k
    is_ev = np.array([t in item.evidence for t in range(n_frames)])
    for L in rows.layers():
        bm = block_masses(rows.weights(L), blocks).cpu().numpy()             # [heads, frames]
        ev = bm[:, is_ev].sum(1)
        ne = bm[:, ~is_ev].sum(1)
        for h in range(bm.shape[0]):
            mass_writer.writerow([item.qid, item.qtype, n_frames, k, L, h, f"{ev[h]:.6f}", f"{ne[h]:.6f}",
                                  f"{1.0 - ev[h] - ne[h]:.6f}"])
            if block_writer is not None:
                for t in range(n_frames):
                    block_writer.writerow([item.qid, item.qtype, n_frames, k, L, h, t, int(is_ev[t]),
                                           f"{bm[h, t]:.6f}"])
            if is_ev.any() and (~is_ev).any():
                auc_pos[(L, h)].extend(bm[h, is_ev].tolist())
                auc_neg[(L, h)].extend(bm[h, ~is_ev].tolist())


def main() -> int:
    args = build_parser().parse_args()
    bspec = resolve_backbone(args)
    data = resolve_data(args)
    spec, rows_name = data.spec, data.split_name
    args.qtypes = args.qtypes or list(spec.probe_qtypes or spec.qtypes)
    out = new_run_dir(args.output, job_tag())
    write_config(out, {**vars(args), "cond": "base", "rows": rows_name, "backbone": bspec.name,
                       "model_id": bspec.model_id})
    layout = "paper" if args.arm == "plain" else "question-first"
    fenced = args.arm in ("fenced", "gated")

    rt = load_model(bspec, max_pixels=args.max_pixels, res=args.res)
    model, processor, tok = rt.model, rt.processor, rt.tokenizer
    layers = get_layers(model)
    sid = bb.special_ids(bspec, tok)
    reader = make_reader(rt, spec, hooks=True)

    mass_f = open(out / "mass.csv", "w", newline="")
    mass_w = csv.writer(mass_f)
    mass_w.writerow(["qid", "qtype", "N", "k", "layer", "head", "evid_mass", "nonevid_mass", "other_mass"])
    blk_f = open(out / "block_mass.csv", "w", newline="")
    blk_w = csv.writer(blk_f)
    blk_w.writerow(["qid", "qtype", "N", "k", "layer", "head", "block", "is_evid", "mass"])
    smp_f = open(out / "samples.csv", "w", newline="")
    smp_w = csv.writer(smp_f)
    smp_w.writerow(["qid", "qtype", "N", "k", "gold", "seq_tokens", "margin", "pred_label", "first_token_correct"])
    auc_pos: Dict[HeadKey, List[float]] = defaultdict(list)
    auc_neg: Dict[HeadKey, List[float]] = defaultdict(list)
    totals: Dict[str, int] = defaultdict(int)
    t0 = time.time()

    items = photo_items(args, data, tok, totals)
    rows = AttentionRows(layers, args.layers, backbone=bspec.name)   # row -1: the answer row is the last position
    with rows:
        for item in items:
            NF = len(item.frames)
            k = item.k
            enc = encode_item(item, bspec, processor, layout, rt.device)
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
            mask = pos = None
            if fenced:
                keep = [t in item.evidence for t in range(NF)] if args.arm == "gated" else None
                mask, pos = bb.fenced_setup(bspec, model, enc, blocks, fin, keep)
            rows.clear()
            lg = dense_forward(reader, enc, mask=mask, position_ids=pos).logits
            vl = np.array([float(lg[t]) for t in item.vocab_ids])
            if item.gold_index is not None:
                m, pred = margin_of(vl, item.gold_index)
                smp_w.writerow([item.qid, item.qtype, NF, k, item.gold, seq, f"{m:.4f}", item.labels[pred],
                                int(pred == item.gold_index)])
            else:
                smp_w.writerow([item.qid, item.qtype, NF, k, item.gold, seq, "", item.labels[int(np.argmax(vl))], ""])
            write_masses(item, rows, blocks, mass_w, None if args.no_block_csv else blk_w, auc_pos, auc_neg)
            rows.clear()
            totals["samples"] += 1
            mass_f.flush()
            blk_f.flush()
            smp_f.flush()
            if totals["samples"] % 10 == 0:
                print(f"  {item.qtype}: {totals['samples']} samples ({time.time() - t0:.0f}s)", flush=True)

    reader.hooks.remove()
    mass_f.close()
    blk_f.close()
    smp_f.close()
    auc = {f"L{L}_h{h}": rank_auc(np.array(auc_pos[(L, h)]), np.array(auc_neg[(L, h)])) for (L, h) in sorted(auc_pos)}
    (out / "auc.json").write_text(json.dumps(auc, indent=1))
    agg = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    with open(out / "mass.csv") as fh:
        for r in csv.DictReader(fh):
            a = agg[(r["qtype"], int(r["k"]), int(r["layer"]))]
            a[0] += float(r["evid_mass"]); a[1] += float(r["nonevid_mass"]); a[2] += float(r["other_mass"]); a[3] += 1
    lines = [f"=== ATTN PHOTO arm={args.arm} {spec.name}/{rows_name} qtypes={args.qtypes} "
             f"layers={args.layers} samples={totals['samples']} "
             f"(skips: {dict((k_, v) for k_, v in totals.items() if k_.startswith(('too', 'no_', 'lay', 'gold')))}) ==="]
    for (qt, k, L) in sorted(agg):
        a = agg[(qt, k, L)]
        lines.append(f"  {qt:16s} k={k:<3d} L{L:<3d} evid {a[0]/a[3]:.4f}  nonevid {a[1]/a[3]:.4f}  other {a[2]/a[3]:.4f}  (head-mean, n_rows={a[3]})")
    best = sorted(auc.items(), key=lambda kv: -kv[1])[:8]
    lines.append("  headscan top: " + ", ".join(f"{k_} {v:.4f}" for k_, v in best))
    acc_rows = [r for r in csv.DictReader(open(out / "samples.csv")) if r["first_token_correct"] != ""]
    if acc_rows:
        by = defaultdict(list)
        for r in acc_rows:
            by[r["qtype"]].append((int(r["first_token_correct"]), float(r["margin"])))
        for qt, v in sorted(by.items()):
            lines.append(f"  first-token {qt:16s} acc {np.mean([x[0] for x in v]):.3f}  median margin {np.median([x[1] for x in v]):+.3f}  n={len(v)}")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
