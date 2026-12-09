#!/usr/bin/env python3
"""Single-frame influence at the answer ("Hahn" flip probe) as a function of N, on any dataset that defines a
flip pair and any backbone of the registry — DIAG cells D1 / D3 / D6 on official MMReD rows
(docs/DIAGNOSTICS_2026-09-22.md §2) and, since 2026-12, MMReD's other qtypes and the video datasets.

A pair is the dataset's (core.data.DatasetSpec.flip_pair -> FlipPair): the published row, a flip member that
differs from it in one frame, and a control member whose one changed frame keeps the answer.
  MMReD (core/data/mmred_flips.py; members re-rendered with the official renderer, the base member's frames
  md5-compared with the stored renders as an environment canary):
    steps_in_room                     gold k -> k+1: the asked character moved INTO the asked room in one
                                      non-evidence frame; control = a third room, k unchanged       (kind evid)
    char_at_frame / n_char_at_frame   the asked step's frame is edited so the answer changes; control = a
                                      comparable edit in another frame                              (kind needle)
    every other qtype                 the first single-character move that changes the gold to another answer of
                                      the vocabulary; control = a move that keeps it                (kind generic)
  Video, planted rows (core.data.videoqa): one evidence frame replaced by the nearest unused filler, control = a
  filler replaced the same way. The question keeps its answer; the reading is the drop of its margin (kind ablate).
Per pair: ||delta h|| at the answer row (`final`) and, under the fence, at the flipped frame's slot (`slot_t`);
first-token margins over the row's answer vocabulary; measured floors (replay = same input twice, ctrl = the
answer-preserving member, perm = frame slots permuted under the fence).

Arms (layouts from core.prompt.build_messages, prompt text byte-identical across members):
  plain   paper layout (images then question), no fence           -> the deployed model
  qfirst  question-first (their --prefix_question), no fence       -> the method's prefix
  fenced  question-first + block fence + per-block position reset  -> loci final + slot_t
  gated   fenced + each member's oracle gate (count: base hides block t, flip exposes it; needle: the needle
          block is the only kept block in both members; ablate: the flip member's gate drops the ablated block)
Anchors (outputs/diag/fits/alpha.json, the Four Walls page §6): plain answer-row alpha 0.43–0.47, question-first
0.77, oracle-gated fence 0.02 (L20, MMReD needle rows, N = 8..128; jobs 156697-156699, 156751, 156781/2).
The three legacy qtypes draw the same pairs as before 2026-12 for a seed (tests/golden/probe/hahn_*/pairs.csv).
The tau / log-N sharpening knobs (D3) and the adapter arms run only from legacy/v2. Layer numbers follow the legacy
convention (hidden_states[L] = output of decoder module L-1).
--gold-set / --max-gold keep the rows whose stratum (the dataset's: MMReD numeric gold, video needle count) is
listed / not above the bound; rows without a stratum pass.
Outputs (run dir): pairs.csv, logits.csv, controls.csv, report.txt, config.json, audit_pair0/.
Usage:
  python experiments/probe_hahn.py --config seq_len_8 --qtypes steps_in_room --limit 30 \\
      --arms plain qfirst fenced --output outputs/diag/hahn/steps_in_room/N8
  python experiments/probe_hahn.py --dataset vnbench --protocol planted --n-frames 64 --max-pixels 151200 \\
      --limit 20 --arms plain gated --output outputs/mechanism/m4/vnbench_N64
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from PIL import Image

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.backbones import base as bb  # noqa: E402
from core.data import DatasetSpec, FlipPair, Sample, stratified_order  # noqa: E402
from core.method import Reader, dense_forward, make_reader  # noqa: E402
from experiments._common import (add_data_args, add_model_args, add_row_args, job_tag, load_model,  # noqa: E402
                                 new_run_dir, resolve_backbone, resolve_data, write_config)
from experiments._diag_common import ProbeItem, encode_item, label_index, margin_of, probe_item  # noqa: E402

ARMS = ("plain", "qfirst", "fenced", "gated")
UNFENCED_ARMS = (("plain", "paper"), ("qfirst", "question-first"))     # (arm, layout)
FENCED_ARMS = ("fenced", "gated")
FENCED_LAYOUT = "question-first"
ABLATE_KIND = "ablate"                 # FlipPair.kind of a frame-ablation pair (core.data.videoqa.flip_pair)
PAIR_COLUMNS = ("qid", "qtype", "n_frames", "gold", "flip_t", "flip_kind", "arm", "layer", "locus", "dnorm",
                "base_norm")
LOGIT_COLUMNS = ("qid", "qtype", "n_frames", "gold", "arm", "flip_kind", "margin_base", "margin_flip", "pred_base",
                 "pred_flip", "dlogit")
CONTROL_COLUMNS = ("qid", "qtype", "n_frames", "kind", "arm", "layer", "locus", "dnorm", "base_norm")

Captures = Dict[Tuple[int, str], torch.Tensor]      # (legacy layer, locus) -> the hidden state there


class Tables:
    """pairs.csv, logits.csv and controls.csv of a run."""

    def __init__(self, run_dir: Path) -> None:
        self._files = [open(run_dir / name, "w", newline="") for name in ("pairs.csv", "logits.csv", "controls.csv")]
        self.pairs, self.logits, self.controls = (csv.writer(handle) for handle in self._files)
        self.pairs.writerow(PAIR_COLUMNS)
        self.logits.writerow(LOGIT_COLUMNS)
        self.controls.writerow(CONTROL_COLUMNS)

    def flush(self) -> None:
        for handle in self._files:
            handle.flush()

    def close(self) -> None:
        for handle in self._files:
            handle.close()


@dataclass(frozen=True)
class Probe:
    """What every forward of a run shares."""
    reader: Reader
    hs_layers: Sequence[int]            # legacy layer numbers; decoder module = layer - 1
    arms: Sequence[str]
    max_seq_tokens: int
    tables: Tables


@dataclass
class Tally:
    """What a run counts across its rows."""
    totals: Dict[str, int]
    gold_hist: Dict[str, List[str]]
    canary_same: int = 0
    canary_compared: int = 0


@dataclass(frozen=True)
class PairRun:
    """One flip pair ready to be forwarded: the row as a ProbeItem (its frames are the base member's), the other
    members' frames, and where the golds sit in the answer vocabulary."""
    item: ProbeItem
    pair: FlipPair
    flip_frames: List[Image.Image]
    ctrl_frames: Optional[List[Image.Image]]
    flip_index: Optional[int]           # the flip member's gold in item.labels (None = no label, no margin row)

    @property
    def n_frames(self) -> int:
        return len(self.item.frames)

    @property
    def with_controls(self) -> bool:
        return self.ctrl_frames is not None


# ------------------------------------------------------------------ members

class NullEdit(AssertionError):
    """A member whose one edited frame equals the base frame byte for byte. On an ablation pair that is a property
    of the video (a still passage: the replacement pool frame is the same picture; VNBench video9812 at N = 64,
    job 346251) and the row is skipped; on a rendered pair it is a renderer error and stays fatal."""


def assert_pair_identity(a: List[bytes], b: List[bytes], t: int, tag: str) -> None:
    for i, (x, y) in enumerate(zip(a, b)):
        same = hashlib.sha256(x).hexdigest() == hashlib.sha256(y).hexdigest()
        if i == t and same:
            raise NullEdit(f"[{tag}] edited frame {i} is byte-identical")
        if i != t and not same:
            raise AssertionError(f"[{tag}] non-edited frame {i} differs between members")


def pixel_md5(image_bytes: bytes) -> str:
    """md5 of the decoded RGB pixels: PNG bytes differ across matplotlib versions only in the
    'Software' text chunk (prepare_data --verify passes on pixel identity, 2026-09-21)."""
    return hashlib.md5(np.asarray(Image.open(io.BytesIO(image_bytes)).convert("RGB")).tobytes()).hexdigest()


def to_frames(blobs: Sequence[bytes]) -> List[Image.Image]:
    return [Image.open(io.BytesIO(b)).convert("RGB") for b in blobs]


def read_members(pair: FlipPair, qid: str) -> Tuple[List[bytes], List[bytes], Optional[List[bytes]]]:
    """The members' frame files as bytes, after checking that each differs from the base in its one frame only."""
    base = [path.read_bytes() for path in pair.base_frames]
    flip = [path.read_bytes() for path in pair.flip_frames]
    assert_pair_identity(base, flip, pair.flip_t, qid)
    if not pair.ctrl_frames:
        return base, flip, None
    ctrl = [path.read_bytes() for path in pair.ctrl_frames]
    assert_pair_identity(base, ctrl, pair.ctrl_t, qid)
    return base, flip, ctrl


def render_canary(sample: Sample, pair: FlipPair, base_blobs: Sequence[bytes]) -> Tuple[int, int]:
    """(frames whose pixels equal the stored frame, frames compared) for a base member the dataset re-made
    (MMReD re-renders it); (0, 0) when the base member is the stored frames themselves."""
    if pair.base_frames == sample.frame_paths:
        return 0, 0
    same = compared = 0
    for stored, blob in zip(sample.frame_paths, base_blobs):
        if stored.exists():
            compared += 1
            same += pixel_md5(stored.read_bytes()) == pixel_md5(blob)        # pixels, not file bytes
    return same, compared


# ------------------------------------------------------------------ forwards + rows

def capture(probe: Probe, enc: Dict[str, Any], loci: Dict[str, int], vocab_ids: Sequence[int], mask: Any = None,
            pos: Optional[torch.Tensor] = None) -> Tuple[Captures, np.ndarray]:
    """(hidden states at the loci per captured layer, the answer vocabulary's logits) of one forward."""
    modules = [layer - 1 for layer in probe.hs_layers]
    forward = dense_forward(probe.reader, enc, mask=mask, position_ids=pos, capture_layers=modules)
    captures: Captures = {}
    for layer, module in zip(probe.hs_layers, modules):
        hidden = forward.hidden[module]
        for name, position in loci.items():
            captures[(layer, name)] = hidden[position].float().cpu()
    return captures, np.array([float(forward.logits[token]) for token in vocab_ids])


def write_dnorms(writer: Any, head: Sequence[Any], reference: Captures, other: Captures) -> None:
    """One row per (layer, locus): `head`, then ||reference - other|| and ||reference||."""
    for (layer, name), state in reference.items():
        dnorm = float(torch.linalg.norm(state - other[(layer, name)]))
        writer.writerow([*head, layer, name, f"{dnorm:.6g}", f"{float(torch.linalg.norm(state)):.6g}"])


def write_margins(probe: Probe, run: PairRun, arm: str, kind: str, base_logits: np.ndarray, other_logits: np.ndarray,
                  other_index: Optional[int]) -> None:
    """One logits.csv row: the base member's margin on its gold and the other member's on `other_index`."""
    item = run.item
    if item.gold_index is None or other_index is None:
        return
    margin_base, pred_base = margin_of(base_logits, item.gold_index)
    margin_other, pred_other = margin_of(other_logits, other_index)
    probe.tables.logits.writerow([item.qid, item.qtype, run.n_frames, item.gold, arm, kind, f"{margin_base:.4f}",
                                  f"{margin_other:.4f}", pred_base, pred_other,
                                  f"{float(np.linalg.norm(base_logits - other_logits)):.4f}"])


def encode_member(probe: Probe, run: PairRun, layout: str, frames: Optional[Sequence[Image.Image]] = None
                  ) -> Dict[str, Any]:
    reader = probe.reader
    return encode_item(run.item, reader.bspec, reader.processor, layout, reader.device, frames)


def pair_head(run: PairRun, arm: str) -> List[Any]:
    item = run.item
    return [item.qid, item.qtype, run.n_frames, item.gold, run.pair.flip_t, run.pair.kind, arm]


def control_head(run: PairRun, kind: str, arm: str) -> List[Any]:
    return [run.item.qid, run.item.qtype, run.n_frames, kind, arm]


def run_unfenced(probe: Probe, run: PairRun) -> bool:
    """The plain and qfirst arms of one pair. False = the members' prompts tokenise differently (pair skipped)."""
    item, tables = run.item, probe.tables
    for arm, layout in UNFENCED_ARMS:
        if arm not in probe.arms:
            continue
        enc_base, enc_flip = encode_member(probe, run, layout), encode_member(probe, run, layout, run.flip_frames)
        if not torch.equal(enc_base["input_ids"], enc_flip["input_ids"]):
            print(f"  [skip] {item.qid}: {arm} layout differs", flush=True)
            return False
        loci = {"final": int(enc_base["input_ids"].shape[1]) - 1}
        cap_base, logits_base = capture(probe, enc_base, loci, item.vocab_ids)
        cap_flip, logits_flip = capture(probe, enc_flip, loci, item.vocab_ids)
        write_dnorms(tables.pairs, pair_head(run, arm), cap_base, cap_flip)
        write_margins(probe, run, arm, run.pair.kind, logits_base, logits_flip, run.flip_index)
        if not run.with_controls:
            continue
        cap_replay, _ = capture(probe, enc_base, loci, item.vocab_ids)
        write_dnorms(tables.controls, control_head(run, "replay", arm), cap_base, cap_replay)
        enc_ctrl = encode_member(probe, run, layout, run.ctrl_frames)
        if torch.equal(enc_ctrl["input_ids"], enc_base["input_ids"]):
            cap_ctrl, logits_ctrl = capture(probe, enc_ctrl, loci, item.vocab_ids)
            write_dnorms(tables.controls, control_head(run, "ctrl", arm), cap_base, cap_ctrl)
            write_margins(probe, run, arm, "ctrl", logits_base, logits_ctrl, item.gold_index)
    return True


def permuted_frames(frames: Sequence[Image.Image], fixed: int, rng: random.Random) -> List[Image.Image]:
    """The frames with every slot but `fixed` shuffled (the fence's permutation floor)."""
    order = [index for index in range(len(frames)) if index != fixed]
    rng.shuffle(order)
    perm = list(range(len(frames)))
    j = 0
    for i in range(len(frames)):
        if i != fixed:
            perm[i] = order[j]
            j += 1
    return [frames[perm[i]] for i in range(len(frames))]


def member_gates(probe: Probe, run: PairRun, arm: str, enc_base: Dict[str, Any], blocks: Sequence[Any], fin: int,
                 open_mask: Any) -> Optional[Tuple[Any, Any]]:
    """(base member's mask, flip member's mask) of a fenced arm; None when the gated arm has no evidence labels."""
    if arm == "fenced":
        return open_mask, open_mask
    pair, reader = run.pair, probe.reader
    if pair.base_evidence is None or pair.flip_evidence is None:
        return None
    keep_base = [t in pair.base_evidence for t in range(run.n_frames)]
    keep_flip = [t in pair.flip_evidence for t in range(run.n_frames)]
    mask_base, _ = bb.fenced_setup(reader.bspec, reader.model, enc_base, blocks, fin, keep_base)
    mask_flip, _ = bb.fenced_setup(reader.bspec, reader.model, enc_base, blocks, fin, keep_flip)
    return mask_base, mask_flip


def run_fenced_arm(probe: Probe, run: PairRun, arm: str, encoded: Tuple[Dict[str, Any], Dict[str, Any]],
                   loci: Dict[str, int], masks: Tuple[Any, Any], open_mask: Any, pos: torch.Tensor,
                   rng: random.Random) -> None:
    """One fenced arm of one pair: the flip, then (with controls) replay, the control member and, on the fenced
    arm, the permutation floor."""
    item, tables = run.item, probe.tables
    (enc_base, enc_flip), (mask_base, mask_flip) = encoded, masks
    ids_base = enc_base["input_ids"][0].cpu()
    cap_base, logits_base = capture(probe, enc_base, loci, item.vocab_ids, mask_base, pos)
    cap_flip, logits_flip = capture(probe, enc_flip, loci, item.vocab_ids, mask_flip, pos)
    write_dnorms(tables.pairs, pair_head(run, arm), cap_base, cap_flip)
    write_margins(probe, run, arm, run.pair.kind, logits_base, logits_flip, run.flip_index)
    if not run.with_controls:
        return
    cap_replay, _ = capture(probe, enc_base, loci, item.vocab_ids, mask_base, pos)
    write_dnorms(tables.controls, control_head(run, "replay", arm), cap_base, cap_replay)
    enc_ctrl = encode_member(probe, run, FENCED_LAYOUT, run.ctrl_frames)
    if torch.equal(enc_ctrl["input_ids"][0].cpu(), ids_base):
        cap_ctrl, logits_ctrl = capture(probe, enc_ctrl, loci, item.vocab_ids, mask_base, pos)   # base's gate
        write_dnorms(tables.controls, control_head(run, "ctrl", arm), cap_base, cap_ctrl)
        write_margins(probe, run, arm, "ctrl", logits_base, logits_ctrl, item.gold_index)
    if arm == "fenced":
        enc_perm = encode_member(probe, run, FENCED_LAYOUT, permuted_frames(item.frames, run.pair.flip_t, rng))
        if torch.equal(enc_perm["input_ids"][0].cpu(), ids_base):
            cap_perm, _ = capture(probe, enc_perm, loci, item.vocab_ids, open_mask, pos)
            write_dnorms(tables.controls, control_head(run, "perm", arm), cap_base, cap_perm)


def run_fenced(probe: Probe, run: PairRun, rng: random.Random, totals: Dict[str, int]) -> bool:
    """The fenced and gated arms of one pair. False = the pair is skipped (the members tokenise differently, or
    the prompt does not split into one block per frame); a prompt over --max-seq-tokens is counted, not skipped."""
    reader = probe.reader
    enc_base = encode_member(probe, run, FENCED_LAYOUT)
    enc_flip = encode_member(probe, run, FENCED_LAYOUT, run.flip_frames)
    ids_base = enc_base["input_ids"][0].cpu()
    if not torch.equal(ids_base, enc_flip["input_ids"][0].cpu()):
        print(f"  [skip] {run.item.qid}: fenced layout differs", flush=True)
        return False
    seq = int(ids_base.shape[0])
    if seq > probe.max_seq_tokens:
        totals["too_long"] += 1
        return True
    blocks, fin = bb.blocks(reader.bspec, ids_base, reader.sid, FENCED_LAYOUT)
    if len(blocks) != run.n_frames:
        return False
    loci = {"final": seq - 1, "slot_t": bb.slots(blocks, reader.bspec)[run.pair.flip_t]}
    open_mask, pos = bb.fenced_setup(reader.bspec, reader.model, enc_base, blocks, fin, None)
    for arm in FENCED_ARMS:
        if arm not in probe.arms:
            continue
        masks = member_gates(probe, run, arm, enc_base, blocks, fin, open_mask)
        if masks is None:
            totals["gated_without_labels"] += 1
            continue
        run_fenced_arm(probe, run, arm, (enc_base, enc_flip), loci, masks, open_mask, pos, rng)
    return True


# ------------------------------------------------------------------ the loop

def outside_gold_filter(stratum: Optional[int], max_gold: Optional[int], gold_set: Optional[Set[int]]) -> bool:
    """True when --gold-set / --max-gold leave this row out (a row without a stratum always passes)."""
    if stratum is None:
        return False
    if gold_set is not None:
        return stratum not in gold_set
    return max_gold is not None and stratum > max_gold


def pair_run_of(spec: DatasetSpec, sample: Sample, pair: FlipPair, tokenizer: Any,
                blobs: Tuple[List[bytes], List[bytes], Optional[List[bytes]]]) -> PairRun:
    base_blobs, flip_blobs, ctrl_blobs = blobs
    item = probe_item(spec, sample, tokenizer, frames=to_frames(base_blobs))
    return PairRun(item=item, pair=pair, flip_frames=to_frames(flip_blobs),
                   ctrl_frames=to_frames(ctrl_blobs) if ctrl_blobs is not None else None,
                   flip_index=label_index(pair.flip_gold, item.labels))


def run_sample(probe: Probe, spec: DatasetSpec, sample: Sample, data_root: Path, rng: random.Random,
               work_dir: Path, with_control: bool, tally: Tally) -> bool:
    """One row: its flip pair forwarded under every arm. False = the row gave no measured pair (no flip exists,
    its gold and evidence disagree, or its members do not share one prompt layout)."""
    try:
        pair = spec.flip_pair(sample, data_root, rng, work_dir, with_control=with_control)
    except (AssertionError, ValueError) as exc:          # the row's gold / evidence disagree, or no protocol
        print(f"  [skip] {sample.qid}: {exc}", flush=True)
        return False
    if pair is None:
        return False
    try:
        blobs = read_members(pair, sample.qid)
    except NullEdit as exc:
        if pair.kind != ABLATE_KIND:
            raise
        print(f"  [skip] {sample.qid}: {exc}", flush=True)
        tally.totals["null_edit"] += 1
        return False
    same, compared = render_canary(sample, pair, blobs[0])
    tally.canary_same += same
    tally.canary_compared += compared
    if tally.totals["pairs"] == 0:
        shutil.copytree(work_dir, work_dir.parent / "audit_pair0", dirs_exist_ok=True)
    run = pair_run_of(spec, sample, pair, probe.reader.tokenizer, blobs)
    if not run_unfenced(probe, run):
        return False
    if set(FENCED_ARMS) & set(probe.arms) and not run_fenced(probe, run, rng, tally.totals):
        return False
    tally.gold_hist[sample.qtype].append(sample.answer)
    tally.totals["pairs"] += 1
    probe.tables.flush()
    return True


def summarise(run_dir: Path, header: str, qtypes: Sequence[str], tally: Tally) -> List[str]:
    """report.txt: pairs and skips per qtype, the render canary, median ||delta h|| per (qtype, arm, layer, locus),
    the measured floors, and the margins."""
    totals, gold_hist = tally.totals, tally.gold_hist
    lines = [header]
    for qtype in qtypes:
        hist: Dict[str, int] = defaultdict(int)
        for gold in gold_hist[qtype]:
            hist[gold] += 1
        lines.append(f"[{qtype}] pairs {totals[f'pairs_{qtype}']} skip {totals[f'skip_{qtype}']} gold-hist " +
                     " ".join(f"{gold}:{count}" for gold, count in sorted(hist.items())))
    lines.append("[render canary] base frames pixel-identical to stored renders: "
                 f"{tally.canary_same}/{tally.canary_compared}")
    dnorms: Dict[tuple, List[float]] = defaultdict(list)
    with open(run_dir / "pairs.csv") as handle:
        for row in csv.DictReader(handle):
            dnorms[(row["qtype"], row["arm"], row["layer"], row["locus"])].append(float(row["dnorm"]))
    for key in sorted(dnorms):
        values = np.array(dnorms[key])
        lines.append(f"  {key[0]:16s} {key[1]:7s} L{key[2]:>2s} {key[3]:7s} median dnorm {np.median(values):.4g}  "
                     f"(iqr {np.percentile(values, 25):.4g}-{np.percentile(values, 75):.4g}, n={len(values)})")
    floors: Dict[tuple, List[float]] = defaultdict(list)
    with open(run_dir / "controls.csv") as handle:
        for row in csv.DictReader(handle):
            floors[(row["qtype"], row["kind"], row["arm"], row["locus"])].append(float(row["dnorm"]))
    for key in sorted(floors):
        values = np.array(floors[key])
        lines.append(f"  floor {key[0]:16s} {key[1]:6s} {key[2]:7s} {key[3]:7s} median {np.median(values):.4g} "
                     f"max {values.max():.4g} n={len(values)}")
    margins: Dict[tuple, List[tuple]] = defaultdict(list)
    with open(run_dir / "logits.csv") as handle:
        for row in csv.DictReader(handle):
            if row["flip_kind"] != "ctrl":
                margins[(row["qtype"], row["arm"])].append((float(row["margin_base"]), row["pred_base"],
                                                           row["pred_flip"]))
    for key in sorted(margins):
        rows = margins[key]
        lines.append(f"  margin {key[0]:16s} {key[1]:7s} median base {np.median([row[0] for row in rows]):+.3f}  "
                     f"flip-changes-pred {np.mean([row[1] != row[2] for row in rows]):.2f}  n={len(rows)}")
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(parser.add_argument_group("data"))
    add_model_args(parser.add_argument_group("backbone"), resolution=True)
    rows = parser.add_argument_group("rows (--qtypes default: the dataset's probe cell; steps_in_room on MMReD)")
    add_row_args(rows, limit=50, limit_help="pairs per qtype")
    rows.add_argument("--controls", type=int, default=12, help="pairs per qtype that also run replay/ctrl/perm")
    rows.add_argument("--max-gold", type=int, default=None, help="skip rows whose stratum is above this")
    rows.add_argument("--gold-set", nargs="*", type=int, default=None, help="keep only rows with these strata")
    probe = parser.add_argument_group("probe")
    probe.add_argument("--arms", nargs="+", choices=ARMS, default=["plain", "qfirst", "fenced"])
    probe.add_argument("--hs-layers", nargs="+", type=int, default=[16, 20, 28],
                       help="legacy convention (1-based tuple index)")
    probe.add_argument("--max-seq-tokens", type=int, default=60000,
                       help="skip fenced/gated arms above this prompt length")
    probe.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    bspec = resolve_backbone(args)
    data = resolve_data(args)
    spec = data.spec
    args.qtypes = args.qtypes or list(spec.probe_qtypes or spec.qtypes)
    out = new_run_dir(args.output, job_tag())
    write_config(out, {**vars(args), "cond": "base", "rows": data.split_name, "backbone": bspec.name,
                       "model_id": bspec.model_id})
    gold_set = set(args.gold_set) if args.gold_set else None

    runtime = load_model(bspec, max_pixels=args.max_pixels, res=args.res)
    reader = make_reader(runtime, spec, hooks=True)
    probe = Probe(reader=reader, hs_layers=args.hs_layers, arms=args.arms, max_seq_tokens=args.max_seq_tokens,
                  tables=Tables(out))
    rng = random.Random(args.seed)
    work_dir = Path(tempfile.mkdtemp(prefix="hahn_", dir=str(out)))
    tally = Tally(totals=defaultdict(int), gold_hist=defaultdict(list))
    started = time.time()
    samples = spec.load(data.data_root, data.split_name, args.qtypes)
    for qtype in args.qtypes:
        rows = stratified_order([sample for sample in samples if sample.qtype == qtype], args.seed,
                                key=spec.stratify_key)
        n_done = n_skip = 0
        for sample in rows:
            if n_done >= args.limit:
                break
            measured = (not outside_gold_filter(spec.stratum(sample), args.max_gold, gold_set)
                        and run_sample(probe, spec, sample, data.data_root, rng, work_dir, n_done < args.controls,
                                       tally))
            if not measured:
                n_skip += 1
                continue
            n_done += 1
            if n_done % 5 == 0:
                elapsed = time.time() - started
                print(f"  {qtype}: {n_done}/{args.limit} pairs (skip {n_skip}) {elapsed:.0f}s", flush=True)
        tally.totals[f"skip_{qtype}"] = n_skip
        tally.totals[f"pairs_{qtype}"] = n_done

    reader.hooks.remove()
    probe.tables.close()
    shutil.rmtree(work_dir, ignore_errors=True)
    header = (f"=== HAHN PROBE (official rows; {data.split_name}; qtypes={args.qtypes}; arms={args.arms}; "
              f"hs_layers={args.hs_layers}; pairs={tally.totals['pairs']}; too_long={tally.totals['too_long']}) ===")
    lines = summarise(out, header, args.qtypes, tally)
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
