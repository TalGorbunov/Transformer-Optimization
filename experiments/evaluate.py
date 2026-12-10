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
_twopass / _letters. --readout constrained (2026-12-09) is generation held to the dataset's answer form: the
assistant turn opens with the answer prefix ('{ "answer": "') and every token must keep the text an allowed answer
(MMReD: the official inference's guided_json schema per answer type, core.constrained). For backbones that reason
aloud instead of answering (Qwen2.5-VL-32B on MMReD); unfenced reads only; run dirs carry _constrained.

Anchors (run dirs under outputs/scaleup/ and outputs/diag/; the Four Walls page, which
legacy/v3/experiments/figs/four_walls.py builds):
  MMReD seq_len_8 test, --arm plain (the P column)                         -> 618/1200 = 0.515 (jobs 156676, 159293)
  VNBench planted N=64, --arm gated --fast --two-pass (oracle, O)            -> 0.877; with --gate-npz gate_L20_fit{B,A}.npz
                      on the held-out fold (G)                              -> 0.866; plain dense read (P) 0.717
  MMReD seq_len_8 test, two-pass oracle / --gate-npz gate_L20_seq16train.npz -> 0.63 / 0.56 overall (231593 / 231609)
The one-time port checks against the pre-rewrite numbers (arm-a 0.533, p2 45/33/15) run only from legacy/v2.

Outputs (run dir): config.json, eval.csv (one row per sample), summary.csv, report.txt. eval.csv is appended row by
row (2026-12): a walltime kill loses at most the row in flight, and --resume RUN_DIR (with the run's own flags, no
--output) keeps the rows on disk and runs the rest; the finished files equal an uninterrupted run's.
Usage:
  python experiments/evaluate.py --config seq_len_8 --split test --arm plain --limit 20 --output outputs/_scratch/eval
  python experiments/evaluate.py --dataset vnbench --protocol planted --n-frames 64 --arm gated --fast --two-pass \
      --gate-npz outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/fits/gate_L20_fitB.npz --output ...
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.backbones import BackboneSpec  # noqa: E402
from core.backbones import base as bb  # noqa: E402
from core.data import Sample  # noqa: E402
from core.data.videoqa import UNIT_OFFSETS  # noqa: E402
from core.method import (CAPTION_MODES, MASK_MODES, POSITION_MODES, READOUTS, LinearGate, PassResult,  # noqa: E402
                         ReadGeometry, Reader, SkipRow, answer_of, kept_indices, kept_sample, load_gate,
                         load_kept_sets, make_reader, one_pass, option_letters, read, two_pass)
from core.metrics import bootstrap_ci  # noqa: E402
from core.prompt import ARMS, LAYOUTS, Arm  # noqa: E402
from experiments._common import (DataSelection, RowWriter, add_data_args, add_model_args,  # noqa: E402
                                 add_output_args, add_row_args, load_model, open_run_dir, resolve_backbone,
                                 resolve_data, select_rows, write_config)

PROGRESS_EVERY = 25                 # rows between two progress lines
RAW_CSV_CHARS = 160                 # eval.csv keeps the head of the generated text
FLAGS_ARM = "flags"                 # the name of an arm spelled out with --layout / --fence / --gate
SUMMARY_HEADER = ("group", "n", "correct", "acc", "ci_lo", "ci_hi")
COUNT_COLUMNS = ("seq_len", "correct", "parse_ok", "n_evid", "n_read", "gate_fp", "gate_fn", "read_fp", "read_fn",
                 "tokens", "tokens_per_frame")   # eval.csv columns that are integers when they are not blank
SummaryRow = Tuple[Any, ...]        # one summary.csv row, in SUMMARY_HEADER's order


@dataclass(frozen=True)
class EvalPlan:
    """What the command line decides before any row is loaded."""
    data: DataSelection
    backbone: BackboneSpec
    arm: Arm                               # layout, fence and the arm's own gate (none | oracle)
    gate: str                              # none | oracle | model (a --gate-npz gate in the oracle's place)
    gate_fn: Optional[LinearGate]
    gate_layers: Sequence[int]             # decoder modules whose slot states the fitted gate reads
    geometry: ReadGeometry                 # the two-pass read's ablation knobs
    regime: str                            # "" (the full prompt) | T | E-<unit>
    read: str                              # one-pass | two-pass<geometry tag>
    run_tag: str                           # the run dir's name after its timestamp


@dataclass(frozen=True)
class EvalRows:
    """The rows to run, and what the selection dropped."""
    samples: List[Sample]
    qids_missing: int                      # qids of --qids-file that the split does not hold
    without_evidence: int                  # --unit on a dataset without evidence splits: rows with no evidence frame


@dataclass(frozen=True)
class RowRead:
    """One row's answer before scoring, with the read path's own eval.csv columns and progress detail."""
    raw: str
    first_logits: Optional[torch.Tensor]
    columns: Dict[str, Any]
    progress: str


@dataclass(frozen=True)
class EvalOutcome:
    """Everything the row loop produced."""
    records: List[Dict[str, Any]]          # eval.csv rows
    used: List[Sample]                     # the samples behind `records`, in order
    preds: List[Optional[str]]
    counts: Dict[str, int]                 # gold_mismatch, parse_fail and the SkipRow reasons


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(parser.add_argument_group("data"))
    add_model_args(parser.add_argument_group("backbone"))
    rows = parser.add_argument_group("rows (the first budget that is set: --qids-file, --limit-per-qtype, --per-qtype)")
    add_row_args(rows, limit=0, limit_help="rows after stratified_order (class-interleaved); 0 = all")
    rows.add_argument("--qids-file", type=Path, default=None, help="one qid per line; pins the rows and their order")
    rows.add_argument("--limit-per-qtype", type=int, default=0, help="rows per qtype in JSON order (legacy semantics)")
    rows.add_argument("--per-qtype", type=int, default=0,
                      help="rows per qtype after a per-qtype stratified_order (the S1-S3 row budget)")
    contract = parser.add_argument_group("eval contract")
    contract.add_argument("--arm", choices=sorted(ARMS), default=None,
                          help="(layout, fence, gate) triple; replaces the three flags")
    contract.add_argument("--layout", choices=LAYOUTS, default=None, help="default: paper (frames, then the question)")
    contract.add_argument("--fence", action="store_true", help="every frame in its own block, per-block position reset")
    contract.add_argument("--gate", choices=["none", "oracle"], default=None)
    contract.add_argument("--gate-npz", type=Path, default=None,
                          help="a fitted gate (gate_fit.py --save-gate: layer in legacy numbering, mu, sd, w, b) "
                               "replaces the arm's oracle on the batched path (--fast): run dir column n_evid = blocks "
                               "kept, gate_fp / gate_fn vs the labels")
    contract.add_argument("--fast", action="store_true",
                          help="fenced arms through the batched path (core.fastpath): no mask, per-frame encoding, the "
                               "read sees prefix + kept blocks only")
    contract.add_argument("--chunk-tokens", type=int, default=16000, help="--fast: tokens per batch of blocks")
    contract.add_argument("--max-seq-tokens", type=int, default=24000, help="refuse the dense fenced path above this")
    add_two_pass_args(parser.add_argument_group("two-pass read (THE METHOD)"))
    readout = parser.add_argument_group("readout")
    readout.add_argument("--readout", choices=READOUTS, default="generate",
                         help="letters = forced choice among the option letters at the first answer token "
                              "(their logits; no parsing; MCQ datasets only); constrained = generation held to "
                              "the dataset's answer form after its answer prefix (unfenced reads only)")
    readout.add_argument("--max-new-tokens", type=int, default=24)
    unit = parser.add_argument_group("UNIT baseline")
    unit.add_argument("--res", choices=("lo", "hi"), default=None,
                      help="the backbone's named resolution mode (replaces --max-pixels)")
    unit.add_argument("--unit", choices=sorted(UNIT_OFFSETS), default=None,
                      help="regime E: only the evidence units, read at this unit (video: names the split; MMReD: "
                           "'frame' on --config)")
    unit.add_argument("--no-frames", action="store_true", help="regime T: the question alone, no image")
    add_output_args(parser.add_argument_group("run dir"))
    return parser


def add_two_pass_args(group: Any) -> None:
    group.add_argument("--two-pass", action="store_true",
                       help="the fenced gated scan (--fast --arm gated [--gate-npz]) decides the kept frames, then "
                            "they are read unfenced in the official layout; eval.csv column kept = their indices")
    group.add_argument("--two-pass-positions", choices=POSITION_MODES, default="packed",
                       help="packed = the kept frames as a k-frame prompt; original = every token at the position it "
                            "had in the full N-frame prompt (variant 2); reset = block 0's positions for every kept "
                            "block; packed-far-question / spread-adjacent-question = the two halves of 'original'")
    group.add_argument("--two-pass-mask", choices=MASK_MODES, default="causal",
                       help="fenced = the kept frames cannot attend each other (block-diagonal), the question sees all")
    group.add_argument("--two-pass-captions", choices=CAPTION_MODES, default="none",
                       help="timestamps = a fixed-width '<0012.3 seconds>' text before each kept frame (an "
                            "ablation layout)")
    group.add_argument("--merge-kept-runs", action="store_true",
                       help="read one kept frame per NEEDLE_DUR window of video time (a dense grid samples a 1 s "
                            "needle several times); eval.csv n_read = frames read, n_evid stays the gate's count")
    group.add_argument("--kept-from", nargs="+", type=Path, default=None,
                       help="two-pass without a scan: re-read the kept sets of finished two-pass runs (their eval.csv "
                            "`kept` column, rows matched by qid) with THIS backbone; rows absent from the files are "
                            "skipped")


# ------------------------------------------------------------------ the plan

def arm_of(args: argparse.Namespace) -> Arm:
    """--arm, or the arm that --layout / --fence / --gate spell out."""
    if args.arm is not None:
        if args.layout is not None or args.fence or args.gate is not None:
            raise SystemExit("--arm replaces --layout/--fence/--gate; do not combine")
        return ARMS[args.arm]
    arm = Arm(FLAGS_ARM, args.layout or "paper", bool(args.fence), args.gate or "none")
    if arm.gate == "oracle" and not arm.fence:
        raise SystemExit("--gate oracle requires --fence (the gate hides blocks)")
    return arm


def check_read_flags(args: argparse.Namespace, arm: Arm, gate: str, geometry: ReadGeometry) -> None:
    """Exit on a combination of read flags that names no run."""
    if args.kept_from is not None and (not args.two_pass or args.fast or arm.fence):
        raise SystemExit("--kept-from is a scan-free two-pass read: --two-pass --arm plain, no --fast")
    if args.two_pass and args.kept_from is None and not (args.fast and gate != "none"):
        raise SystemExit("--two-pass needs the batched fenced scan with a gate: --fast --arm gated [--gate-npz]")
    if not geometry.is_plain and not args.two_pass:
        raise SystemExit("--two-pass-positions / --two-pass-mask / --two-pass-captions shape the two-pass read: "
                         "add --two-pass")
    fenced_decoding = (arm.fence and not args.two_pass) or (args.two_pass and not geometry.is_plain)
    if args.readout == "constrained" and fenced_decoding:
        raise SystemExit("--readout constrained decodes through model.generate: an unfenced arm, or a two-pass read "
                         "with the plain geometry")
    if args.merge_kept_runs and not args.two_pass:
        raise SystemExit("--merge-kept-runs is a two-pass read: add --two-pass")
    if args.fast and not arm.fence:
        raise SystemExit("--fast is the batched FENCED path; it needs a fenced arm")


def run_tag_of(args: argparse.Namespace, regime: str, geometry: ReadGeometry) -> str:
    """faithful[_fast][_mp<N>][_<regime>][_res<mode>][_twopass<geometry>[_merged][_kept-from]][_letters |
    _constrained]: the run dir's name after its timestamp. Table scripts glob on these tags; never rename one."""
    readout_tag = "" if args.readout == "generate" else "_" + args.readout
    kept_tag = "_kept-from" if args.kept_from is not None else ""
    merged_tag = "_merged" if args.merge_kept_runs else ""
    twopass_tag = ("_twopass" + geometry.tag + merged_tag + kept_tag) if args.two_pass else ""
    return (f"faithful{'_fast' if args.fast else ''}"
            f"{'_mp' + str(args.max_pixels) if args.max_pixels else ''}"
            f"{'_' + regime if regime else ''}{'_res' + args.res if args.res else ''}"
            f"{twopass_tag}{readout_tag}")


def plan_of(args: argparse.Namespace) -> EvalPlan:
    """The flags as one EvalPlan; every combination that names no run exits here, before data or model load."""
    data = resolve_data(args, unit=args.unit)
    backbone = resolve_backbone(args)
    gated_flags = args.fast or args.fence or args.gate not in (None, "none")
    if args.no_frames and (args.unit is not None or gated_flags):
        raise SystemExit("--no-frames is the unfenced text-only regime; no --unit/--fast/--fence/--gate")
    if args.unit is not None and gated_flags:
        raise SystemExit("--unit is the unfenced evidence-only regime; no --fast/--fence/--gate")
    if args.res and args.max_pixels:
        raise SystemExit("give --res or --max-pixels, not both")
    arm = arm_of(args)
    gate, gate_fn, gate_layers = arm.gate, None, ()
    if args.gate_npz is not None:
        if not (arm.fence and args.fast):
            raise SystemExit("--gate-npz needs a fenced arm on the batched path (--fast)")
        gate, (gate_fn, gate_layers) = "model", load_gate(args.gate_npz)
    geometry = ReadGeometry(args.two_pass_positions, args.two_pass_mask, args.two_pass_captions)
    check_read_flags(args, arm, gate, geometry)
    regime = "T" if args.no_frames else (f"E-{args.unit}" if args.unit else "")
    read_name = f"two-pass{geometry.tag or '/packed'}" if args.two_pass else "one-pass"
    return EvalPlan(data=data, backbone=backbone, arm=arm, gate=gate, gate_fn=gate_fn, gate_layers=gate_layers,
                    geometry=geometry, regime=regime, read=read_name, run_tag=run_tag_of(args, regime, geometry))


def config_of(args: argparse.Namespace, plan: EvalPlan) -> Dict[str, Any]:
    """config.json before the rows are known: the flags, then what they resolved to."""
    data = plan.data
    return {**vars(args), "frame_set": data.spec.frame_set, "dataset": data.spec.name, "backbone": plan.backbone.name,
            "model_id": plan.backbone.model_id, "split_name": data.split_name, "data_root": str(data.data_root),
            "layout": plan.arm.layout, "fence": plan.arm.fence, "gate": plan.gate, "regime": plan.regime or "full",
            "read": plan.read}


# ------------------------------------------------------------------ rows

def rows_of(args: argparse.Namespace, plan: EvalPlan) -> EvalRows:
    """Load the split and apply the row budget, then the regime (evidence frames only / no frames)."""
    spec, split_name = plan.data.spec, plan.data.split_name
    samples = spec.load(plan.data.data_root, split_name, args.qtypes)
    # a qid may be absent without error under --unit (rows without evidence units) and in a row-skipping split
    selection = select_rows(samples, plan.data, qtypes=args.qtypes, seed=args.seed, qids_file=args.qids_file,
                            strict_qids=args.unit is None and not spec.skips_rows(split_name), limit=args.limit,
                            limit_per_qtype=args.limit_per_qtype, per_qtype=args.per_qtype)
    samples = selection.samples
    without_evidence = 0
    if args.unit is not None and "evidence" not in spec.protocols:     # no evidence split: reduce the config split
        if args.unit != "frame":
            raise SystemExit(f"{spec.name} has one unit (a frame); --unit frame")
        reduced = [spec.evidence_only(sample) for sample in samples]
        without_evidence = sum(1 for sample in reduced if sample is None)
        samples = [sample for sample in reduced if sample is not None]
    if args.no_frames:
        samples = [replace(sample, frame_paths=(), evidence=None, meta={**sample.meta, "protocol": "text"})
                   for sample in samples]
    if args.readout == "letters" and samples:
        option_letters(samples[0])                       # lettered choices are required; fail before the model loads
    if args.readout == "constrained" and samples and spec.answer_form(samples[0]) is None:
        raise SystemExit(f"--readout constrained: {spec.name} states no answer form")
    return EvalRows(samples, selection.qids_missing, without_evidence)


# ------------------------------------------------------------------ one row

def keep_errors(keep: Sequence[bool], evidence: Any) -> Tuple[int, int]:
    """(false positives, false negatives) of a keep list against the evidence labels."""
    false_positives = sum(kept and t not in evidence for t, kept in enumerate(keep))
    false_negatives = sum((not kept) and t in evidence for t, kept in enumerate(keep))
    return false_positives, false_negatives


def reread_stored(plan: EvalPlan, reader: Reader, sample: Sample, kept_sets: Dict[str, List[int]]) -> RowRead:
    """--kept-from: this reader over the kept set an earlier scan stored, no scan."""
    if sample.qid not in kept_sets:
        raise SkipRow("gate_skip")
    stored = kept_sets[sample.qid]
    read_keep = [t in stored for t in range(sample.n_frames)]
    raw, first_logits, n_tokens = read(reader, kept_sample(sample, read_keep), plan.geometry)
    labelled = sample.evidence is not None
    columns = {"n_evid": len(stored), "kept": kept_indices(read_keep), "n_read": sum(read_keep),
               "gate_fp": "" if not labelled else sum(t not in sample.evidence for t in stored),
               "gate_fn": "" if not labelled else sum(t not in stored for t in sample.evidence),
               "tokens": n_tokens}
    return RowRead(raw, first_logits, columns, f" read {n_tokens} tok")


def batched_columns(plan: EvalPlan, sample: Sample, result: PassResult) -> Dict[str, Any]:
    """The batched path's eval.csv columns: the gate's count, the frames read, and (fitted gate on labelled rows)
    the gate's and the read's errors against the labels."""
    gated = result.gate_keep is not None
    judged = plan.gate == "model" and sample.evidence is not None
    gate_fp, gate_fn = keep_errors(result.gate_keep, sample.evidence) if judged else ("", "")
    read_fp, read_fn = keep_errors(result.read_keep, sample.evidence) if judged else ("", "")
    return {"n_evid": sum(result.gate_keep) if gated else "",
            "kept": kept_indices(result.read_keep) if gated else "",
            "n_read": sum(result.read_keep) if gated else "",
            "gate_fp": gate_fp, "gate_fn": gate_fn, "read_fp": read_fp, "read_fn": read_fn,
            "tokens": result.tokens, "tokens_per_frame": result.tokens_per_frame}


def dense_columns(result: PassResult) -> Dict[str, Any]:
    """The dense path's eval.csv columns."""
    gated = result.gate_keep is not None
    return {"n_evid": sum(result.gate_keep) if gated else "", "kept": kept_indices(result.gate_keep) if gated else "",
            "tokens": result.tokens, "tokens_per_frame": ""}


def run_row(args: argparse.Namespace, plan: EvalPlan, reader: Reader, sample: Sample,
            kept_sets: Optional[Dict[str, List[int]]]) -> RowRead:
    """Read one row on the path the flags chose; SkipRow (core.method) when the path cannot read it."""
    if kept_sets is not None:
        return reread_stored(plan, reader, sample, kept_sets)
    if not args.fast:
        result = one_pass(reader, sample, plan.arm, fast=False, max_seq_tokens=args.max_seq_tokens)
        return RowRead(result.raw, result.first_logits, dense_columns(result), "")
    if args.two_pass:                                    # the scan only decides; the kept frames are read unfenced
        result = two_pass(reader, sample, plan.gate_fn, plan.geometry, merge_runs=args.merge_kept_runs,
                          layout=plan.arm.layout, capture_layers=plan.gate_layers, chunk_tokens=args.chunk_tokens)
    else:
        result = one_pass(reader, sample, plan.arm, plan.gate_fn, fast=True, capture_layers=plan.gate_layers,
                          chunk_tokens=args.chunk_tokens, max_seq_tokens=args.max_seq_tokens)
    progress = f" read {result.tokens} tok, {result.tokens_per_frame}/frame"
    return RowRead(result.raw, result.first_logits, batched_columns(plan, sample, result), progress)


def record_of(sample: Sample, raw: str, pred: Optional[str], margin: str, correct: bool,
              path_columns: Dict[str, Any]) -> Dict[str, Any]:
    """One eval.csv row: the shared head, the read path's own columns, then k / unit_eff. The paths differ in which
    columns they write and in what order; both are the csv's contract (never rename, add only at the end)."""
    return {"qid": sample.qid, "qtype": sample.qtype, "seq_len": sample.n_frames, "atype": sample.meta.get("atype", ""),
            "gold": sample.answer, "raw": raw[:RAW_CSV_CHARS].replace("\n", "\\n"),
            "pred": "" if pred is None else pred,
            "correct": int(correct), "parse_ok": int(pred is not None), "letter_margin": margin,
            **path_columns, "k": sample.meta.get("k", ""), "unit_eff": sample.meta.get("unit_eff", "")}


def stored_records(writer: RowWriter, samples: Sequence[Sample]) -> Dict[str, Dict[str, Any]]:
    """--resume: qid -> the row an interrupted run left in eval.csv, its counts as integers again. Exits unless the
    rows are rows of this run, in this run's order (the loop then reproduces the uninterrupted file)."""
    records = {}
    for row in writer.rows:
        records[row["qid"]] = {column: int(value) if column in COUNT_COLUMNS and value != "" else value
                               for column, value in row.items()}
    order = [sample.qid for sample in samples]
    in_order = [qid for qid in order if qid in records] == [row["qid"] for row in writer.rows]
    if len(set(order)) != len(order) or not in_order:
        raise SystemExit(f"{writer.path}: its rows are not a prefix of this run's rows (other flags, or repeated "
                         "qids); it cannot be resumed")
    return records


def run_rows(args: argparse.Namespace, plan: EvalPlan, reader: Reader, samples: Sequence[Sample],
             writer: RowWriter) -> EvalOutcome:
    """The row loop: verify, read, score, record. Every new record goes to `writer` at once; a row the writer
    already holds (--resume) is taken from it, and a row that was skipped before is tried, and skipped, again."""
    spec = plan.data.spec
    outcome = EvalOutcome(records=[], used=[], preds=[], counts=Counter())
    kept_sets = load_kept_sets(args.kept_from) if args.kept_from is not None else None
    stored = stored_records(writer, samples) if writer.rows else {}
    started = time.time()
    for index, sample in enumerate(samples):
        if not spec.verify(sample):
            outcome.counts["gold_mismatch"] += 1
        if sample.qid in stored:
            record = stored[sample.qid]
            pred = record["pred"] if record["parse_ok"] else None
            outcome.counts["parse_fail"] += pred is None
            outcome.used.append(sample)
            outcome.preds.append(pred)
            outcome.records.append(record)
            continue
        try:
            row = run_row(args, plan, reader, sample, kept_sets)
        except SkipRow as skip:
            outcome.counts[skip.reason] += 1
            if skip.detail:
                print(f"  [skip] {sample.qid}: {skip.detail}", flush=True)
            continue
        pred, margin = answer_of(reader.readout, spec, sample, row.raw, row.first_logits)
        outcome.counts["parse_fail"] += pred is None
        outcome.used.append(sample)
        outcome.preds.append(pred)
        outcome.records.append(record_of(sample, row.raw, pred, margin, spec.match(pred, sample), row.columns))
        writer.write(outcome.records[-1])
        if (index + 1) % PROGRESS_EVERY == 0:
            accuracy = sum(record["correct"] for record in outcome.records) / max(1, len(outcome.records))
            print(f"  {index + 1}/{len(samples)} acc={accuracy:.3f}{row.progress} ({time.time() - started:.0f}s)",
                  flush=True)
    return outcome


# ------------------------------------------------------------------ summaries

def head_line(args: argparse.Namespace, plan: EvalPlan, outcome: EvalOutcome, without_evidence: int) -> str:
    """report.txt's first line: the contract, then the counters."""
    spec, records, counts = plan.data.spec, outcome.records, outcome.counts
    tokens = [record["tokens"] for record in records if record.get("tokens") != ""]
    parse_fail = counts["parse_fail"]
    return (f"FAITHFUL dataset={spec.name} split={plan.data.split_name} "
            f"regime={plan.regime or 'full'} res={args.res or 'default'} "
            f"frames={spec.frame_set or 'native'} max_pixels={args.max_pixels or 'default'} "
            f"path={'fast' if args.fast else 'dense'} "
            f"tokens_mean={sum(tokens) / max(1, len(tokens)):.0f} "
            f"backbone={plan.backbone.name} layout={plan.arm.layout} fence={plan.arm.fence} gate={plan.gate} "
            f"read={plan.read} readout={args.readout} "
            f"n={len(records)} "
            f"parse_fail={parse_fail} ({parse_fail / max(1, len(records)):.3f}) "
            f"gold_mismatch={counts['gold_mismatch']} "
            f"gate_skip={counts['gate_skip']} layout_skip={counts['layout_skip']} too_long={counts['too_long']} "
            f"no_evidence={without_evidence}")


def accuracy_row(group: str, flags: Sequence[bool], interval: Optional[Tuple[float, float]]) -> SummaryRow:
    """One summary.csv row for a group of correctness flags; `interval` = its bootstrap bounds, None = not computed."""
    low, high = (f"{bound:.4f}" for bound in interval) if interval is not None else ("", "")
    return (group, len(flags), sum(flags), f"{sum(flags) / len(flags):.4f}", low, high)


def gate_line(records: Sequence[Dict[str, Any]]) -> Optional[str]:
    """The fitted gate against the labels, over the rows that have both; None when there are none."""
    gated = [record for record in records if record.get("gate_fp", "") != ""]
    if not gated:
        return None
    exact = sum(record["gate_fp"] == 0 and record["gate_fn"] == 0 for record in gated)
    mean_fp = sum(record["gate_fp"] for record in gated) / len(gated)
    mean_fn = sum(record["gate_fn"] for record in gated) / len(gated)
    mean_kept = sum(record["n_evid"] for record in gated) / len(gated)
    return (f"  gate: exact set {exact}/{len(gated)} = {exact / len(gated):.3f}, mean fp {mean_fp:.2f}, "
            f"mean fn {mean_fn:.2f}, kept {mean_kept:.2f} blocks")


def summarise(args: argparse.Namespace, plan: EvalPlan, outcome: EvalOutcome,
              without_evidence: int) -> Tuple[List[str], List[SummaryRow]]:
    """(report.txt lines, summary.csv rows) from the recorded flags: overall, per qtype, the gate, per answer type,
    then the dataset's own extra rows."""
    records = outcome.records
    lines = [head_line(args, plan, outcome, without_evidence)]
    summary: List[SummaryRow] = [SUMMARY_HEADER]
    if not records:
        return lines, summary
    flags = [bool(record["correct"]) for record in records]
    low, high = bootstrap_ci(flags)
    lines.append(f"OVERALL acc {sum(flags)}/{len(flags)} = {sum(flags) / len(flags):.3f}  [{low:.3f}, {high:.3f}]")
    summary.append(accuracy_row("all", flags, (low, high)))
    for qtype in sorted({record["qtype"] for record in records}):
        of_qtype = [bool(record["correct"]) for record in records if record["qtype"] == qtype]
        lines.append(f"  {qtype}: {sum(of_qtype)}/{len(of_qtype)} = {sum(of_qtype) / len(of_qtype):.3f}")
        summary.append(accuracy_row(qtype, of_qtype, bootstrap_ci(of_qtype)))
    gate = gate_line(records)
    if gate is not None:
        lines.append(gate)
    for atype in sorted({record["atype"] for record in records if record["atype"] != ""}):
        of_atype = [bool(record["correct"]) for record in records if record["atype"] == atype]
        lines.append(f"  atype {atype}: {sum(of_atype)}/{len(of_atype)} = {sum(of_atype) / len(of_atype):.3f}")
        summary.append(accuracy_row(f"atype_{atype}", of_atype, None))
    for label, (accuracy, count) in plan.data.spec.report_extras(outcome.used, outcome.preds).items():
        lines.append(f"  {label}: n={count} acc={accuracy:.3f}" if count else f"  {label}: n=0")
        summary.append((label, count, "", f"{accuracy:.4f}" if count else "", "", ""))
    return lines, summary


def write_summaries(run_dir: Path, lines: Sequence[str], summary: Sequence[SummaryRow]) -> None:
    """report.txt and summary.csv (eval.csv is the RowWriter's, already on disk)."""
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    with open(run_dir / "summary.csv", "w", newline="") as handle:
        csv.writer(handle).writerows(summary)


# ------------------------------------------------------------------ main

def main() -> int:
    args = build_parser().parse_args()
    plan = plan_of(args)
    spec = plan.data.spec
    config = config_of(args, plan)
    rows = rows_of(args, plan)
    if rows.qids_missing:
        config["qids_missing"] = rows.qids_missing
    config["rows_without_evidence"] = rows.without_evidence
    run_dir = open_run_dir(args, plan.run_tag, config)
    if (run_dir / "report.txt").exists():
        raise SystemExit(f"{run_dir} is complete (report.txt exists); nothing to resume")
    print(f"[rows] {len(rows.samples)} from {spec.name}/{plan.data.split_name} backbone={plan.backbone.name} "
          f"layout={plan.arm.layout} fence={plan.arm.fence} gate={plan.gate} regime={plan.regime or 'full'} "
          f"read={plan.read} readout={args.readout} load={getattr(spec, 'last_load', {}) or 'n/a'}", flush=True)

    runtime = load_model(plan.backbone, max_pixels=args.max_pixels)
    res_kwargs = bb.set_resolution(plan.backbone, runtime.processor, args.res)
    if res_kwargs:
        print(f"[model] resolution mode {args.res}: {res_kwargs}", flush=True)
    if res_kwargs and args.resume is None:               # a resumed run keeps the config its first invocation wrote
        config["res_kwargs"] = res_kwargs
        write_config(run_dir, config)
    # the mask hooks: the dense fenced path, and every two-pass read whose geometry is not the plain packed one
    needs_hooks = (plan.arm.fence and not args.fast) or (args.two_pass and not plan.geometry.is_plain)
    reader = make_reader(runtime, spec, readout=args.readout, max_new=args.max_new_tokens, hooks=needs_hooks)
    writer = RowWriter(run_dir / "eval.csv", resume=args.resume is not None)
    outcome = run_rows(args, plan, reader, rows.samples, writer)
    writer.close()
    if reader.hooks is not None:
        reader.hooks.remove()

    lines, summary = summarise(args, plan, outcome, rows.without_evidence)
    write_summaries(run_dir, lines, summary)
    print("\n".join(lines))
    print("wrote", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
