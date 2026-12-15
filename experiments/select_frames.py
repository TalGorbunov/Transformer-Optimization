#!/usr/bin/env python3
"""Choose the frames a two-pass read keeps, outside evaluate.py: writes `qid,kept` csv files that
`evaluate.py --two-pass --arm plain --kept-from <csv>` reads with any backbone (the scan-free read). Two selectors
(MECHANISM cells C1 and B2, outputs/mechanism/CAMPAIGN_BRIEF.md):

  gate    (CPU) a fitted linear gate (gate_fit.py --save-gate) applied to the slot states of a gate_capture.py run
          of the cell that will be read. The fenced scan's states do not depend on the gate, so one capture serves
          every gate: --gate-npz is one gate for every row; --folds-dir (the layout of gate_folds.py: fold<f>.npz
          beside fold<f>_train_groups.txt) gives each row the gate whose training groups do not hold the row's
          group. The decision is core.method.LinearGate, the rule evaluate.py --gate-npz applies inside the scan,
          on the same states (bf16 states are stored in float16 without loss).
  siglip  (GPU) the cheap-selector baseline: every frame is scored by the cosine similarity of its SigLIP image
          embedding with the question's SigLIP text embedding, and the k best are kept. --k takes numbers and the
          word `evidence` (k = the row's own number of evidence frames: an oracle count, rows without labels are
          left out of that file). Ties go to the earlier frame. The text goes through the checkpoint's own
          tokenizer.json (its normalizer holds SigLIP's lower-casing and punctuation removal), padded to the
          model's 64 tokens: the sentencepiece wrapper is not installed in .venv.

Outputs (run dir): config.json; kept.csv (gate) or kept_k<k>.csv per --k (siglip) with qid, kept (space-separated
frame indices), n_frames, source; report.txt (each file against the evidence labels: exact set, mean false
positives / false negatives, evidence recall). siglip also writes scores.csv (one row per sample, appended as it
is scored; --resume RUN_DIR continues) from which the kept files are derived.
Anchors: none yet (new 2026-12). S0 of the MECHANISM campaign checks the gate selector against the in-scan gate on
the same rows (equal kept sets). Pinned by tests/test_select_frames.py.
Usage:
  python experiments/select_frames.py gate --capture <gate_capture run> --folds-dir <gate_folds dir> --output ...
  python experiments/select_frames.py siglip --dataset vnbench --protocol planted --n-frames 64 --frame-set native \\
      --k evidence 4 8 --output ...
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.data import Sample  # noqa: E402
from core.method import LinearGate, kept_indices, load_gate  # noqa: E402
from experiments._common import (RowWriter, add_data_args, add_output_args, add_row_args, job_tag,  # noqa: E402
                                 open_run_dir, resolve_data, select_rows)
from experiments._gate_common import Capture, load_capture, read_groups  # noqa: E402
from experiments.gate_folds import GATE_NAME, TRAIN_GROUPS_NAME  # noqa: E402

SIGLIP_MODEL = "google/siglip-base-patch16-224"     # the only CLIP-family checkpoint in the HF cache (2026-12)
SIGLIP_TEXT_TOKENS = 64                             # the checkpoint's text length; it was trained on padded text
EVIDENCE_K = "evidence"                             # --k word: keep as many frames as the row has evidence frames
KEPT_COLUMNS = ("qid", "kept", "n_frames", "source")
SCORE_COLUMNS = ("qid", "qtype", "n_frames", "evidence", "labelled", "scores")


@dataclass(frozen=True)
class KeptRow:
    """One row of a kept file; `evidence` (None = unlabelled) is only used for the report."""
    qid: str
    keep: List[bool]
    evidence: Optional[FrozenSet[int]]
    source: str


# ------------------------------------------------------------------ what both selectors write

def write_kept(path: Path, rows: Sequence[KeptRow]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=KEPT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({"qid": row.qid, "kept": kept_indices(row.keep), "n_frames": len(row.keep),
                             "source": row.source})


def quality_line(name: str, rows: Sequence[KeptRow]) -> str:
    """One report line: the kept sets against the evidence labels (labelled rows only)."""
    labelled = [row for row in rows if row.evidence is not None]
    if not labelled:
        return f"{name}: {len(rows)} rows, no evidence labels"
    exact, false_positives, false_negatives, recalls, kept = 0, 0, 0, [], 0
    for row in labelled:
        chosen = {index for index, flag in enumerate(row.keep) if flag}
        exact += chosen == set(row.evidence)
        false_positives += len(chosen - row.evidence)
        false_negatives += len(row.evidence - chosen)
        kept += len(chosen)
        if row.evidence:
            recalls.append(len(chosen & row.evidence) / len(row.evidence))
    count = len(labelled)
    recall = sum(recalls) / len(recalls) if recalls else float("nan")
    return (f"{name}: {len(rows)} rows ({count} labelled)  exact set {exact}/{count} = {exact / count:.3f}  "
            f"mean fp {false_positives / count:.2f}  mean fn {false_negatives / count:.2f}  "
            f"evidence recall {recall:.3f}  kept {kept / count:.2f} frames")


def write_report(run_dir: Path, lines: Sequence[str]) -> None:
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", run_dir)


# ------------------------------------------------------------------ gate

def gate_keep(gate: LinearGate, capture: Capture, layer_index: int, first: int, n_frames: int) -> List[bool]:
    states = capture.states[first:first + n_frames, layer_index].astype(np.float32)
    return gate({gate.module: torch.from_numpy(states)}, 0)


def layer_index_of(gate: LinearGate, capture: Capture, gate_path: Path) -> int:
    layer = gate.module + 1                              # legacy layer number = decoder module + 1
    if layer not in capture.layers:
        raise SystemExit(f"{gate_path} reads layer {layer}; {capture.run_dir} holds layers {capture.layers}")
    return capture.layers.index(layer)


def fold_gates(folds_dir: Path) -> Dict[Path, FrozenSet[str]]:
    """gate file -> the groups it was trained on, for every fold<f>.npz of a gate_folds.py directory."""
    gates: Dict[Path, FrozenSet[str]] = {}
    fold = 0
    while (folds_dir / TRAIN_GROUPS_NAME.format(fold=fold)).is_file():
        gate_path = folds_dir / GATE_NAME.format(fold=fold)
        if not gate_path.is_file():
            raise SystemExit(f"{gate_path} is missing (gate_fit.py --save-gate for fold {fold} has not run)")
        gates[gate_path] = frozenset(read_groups(folds_dir / TRAIN_GROUPS_NAME.format(fold=fold)))
        fold += 1
    if not gates:
        raise SystemExit(f"{folds_dir}: no {TRAIN_GROUPS_NAME.format(fold=0)} (not a gate_folds.py directory)")
    return gates


def held_out_gate(group: str, gates: Dict[Path, FrozenSet[str]], folds_dir: Path) -> Path:
    """The one gate that never saw `group`."""
    unseen = [gate_path for gate_path, trained_on in gates.items() if group not in trained_on]
    if len(unseen) != 1:
        raise SystemExit(f"group {group!r} is held out by {len(unseen)} folds of {folds_dir}, expected exactly one "
                         "(the capture and the folds must come from the same groups)")
    return unseen[0]


def select_by_gate(capture: Capture, gate_npz: Optional[Path], folds_dir: Optional[Path]) -> List[KeptRow]:
    gates = {gate_npz: frozenset()} if gate_npz is not None else fold_gates(folds_dir)
    loaded = {gate_path: load_gate(gate_path)[0] for gate_path in gates}
    layer_index = {gate_path: layer_index_of(gate, capture, gate_path) for gate_path, gate in loaded.items()}
    rows: List[KeptRow] = []
    for row in capture.rows:
        gate_path = gate_npz if gate_npz is not None else held_out_gate(row.group, gates, folds_dir)
        keep = gate_keep(loaded[gate_path], capture, layer_index[gate_path], row.first, row.n_frames)
        labels = capture.is_evidence[row.first:row.first + row.n_frames]
        evidence = frozenset(index for index, flag in enumerate(labels.tolist()) if flag)
        rows.append(KeptRow(qid=row.qid, keep=keep, evidence=evidence, source=gate_path.name))
    return rows


def run_gate(args: argparse.Namespace) -> int:
    if (args.gate_npz is None) == (args.folds_dir is None):
        raise SystemExit("give --gate-npz (one gate for every row) or --folds-dir (held-out gates), not both")
    capture = load_capture(args.capture)
    config = {**vars(args), "capture_run": str(capture.run_dir)}
    run_dir = open_run_dir(args, f"gate_{job_tag()}", config)
    rows = select_by_gate(capture, args.gate_npz, args.folds_dir)
    write_kept(run_dir / "kept.csv", rows)
    per_gate: Dict[str, List[KeptRow]] = {}
    for row in rows:
        per_gate.setdefault(row.source, []).append(row)
    lines = [f"gate selector on {capture.run_dir}", quality_line("kept.csv", rows)]
    lines += [quality_line(f"  {source}", subset) for source, subset in sorted(per_gate.items())]
    write_report(run_dir, lines)
    return 0


# ------------------------------------------------------------------ siglip

@dataclass(frozen=True)
class SiglipScorer:
    model: Any
    tokenizer: Any
    image_processor: Any
    device: torch.device
    batch_size: int


def load_siglip(model_id: str, batch_size: int) -> SiglipScorer:
    """The SigLIP model, its image processor, and its text tokenizer built from the checkpoint's tokenizer.json."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoImageProcessor, PreTrainedTokenizerFast, SiglipModel

    local = Path(model_id) / "tokenizer.json"
    tokenizer_file = str(local) if local.is_file() else hf_hub_download(model_id, "tokenizer.json")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_file, eos_token="</s>", pad_token="</s>",
                                        unk_token="<unk>", model_max_length=SIGLIP_TEXT_TOKENS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SiglipModel.from_pretrained(model_id).to(device).eval()
    return SiglipScorer(model, tokenizer, AutoImageProcessor.from_pretrained(model_id), device, batch_size)


def unit_rows(features: torch.Tensor) -> torch.Tensor:
    return features / features.norm(dim=-1, keepdim=True)


def frame_scores(scorer: SiglipScorer, question: str, images: Sequence[Any]) -> List[float]:
    """Cosine similarity of each image with the question, in frame order."""
    text = scorer.tokenizer([question], padding="max_length", truncation=True, max_length=SIGLIP_TEXT_TOKENS,
                            return_tensors="pt")
    scores: List[float] = []
    with torch.inference_mode():
        text_features = unit_rows(scorer.model.get_text_features(input_ids=text["input_ids"].to(scorer.device)))
        for start in range(0, len(images), scorer.batch_size):
            batch = scorer.image_processor(images=list(images[start:start + scorer.batch_size]), return_tensors="pt")
            image_features = unit_rows(scorer.model.get_image_features(
                pixel_values=batch["pixel_values"].to(scorer.device)))
            scores += (image_features @ text_features[0]).float().cpu().tolist()
    return scores


def score_record(sample: Sample, scores: Sequence[float]) -> Dict[str, Any]:
    evidence = "" if sample.evidence is None else " ".join(str(index) for index in sorted(sample.evidence))
    return {"qid": sample.qid, "qtype": sample.qtype, "n_frames": sample.n_frames, "evidence": evidence,
            "labelled": int(sample.evidence is not None), "scores": " ".join(f"{score:.4f}" for score in scores)}


def top_k(scores: Sequence[float], k: int) -> List[bool]:
    """Keep flags of the k highest scores; a tie goes to the earlier frame; k >= len keeps every frame."""
    ranked = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    chosen = set(ranked[:max(k, 0)])
    return [index in chosen for index in range(len(scores))]


def kept_rows_of_scores(records: Sequence[Dict[str, str]], k_name: str) -> List[KeptRow]:
    """The kept file of one --k value from the rows of scores.csv (strings, as the file holds them)."""
    rows: List[KeptRow] = []
    for record in records:
        labelled = record["labelled"] == "1"
        evidence = frozenset(int(index) for index in record["evidence"].split()) if labelled else None
        if k_name == EVIDENCE_K and evidence is None:
            continue
        k = len(evidence) if k_name == EVIDENCE_K else int(k_name)
        scores = [float(score) for score in record["scores"].split()]
        rows.append(KeptRow(qid=record["qid"], keep=top_k(scores, k), evidence=evidence, source=f"siglip_k{k_name}"))
    return rows


def check_k_names(k_names: Sequence[str]) -> None:
    bad = [name for name in k_names if name != EVIDENCE_K and not (name.isdigit() and int(name) > 0)]
    if bad:
        raise SystemExit(f"--k takes positive numbers and the word {EVIDENCE_K!r}; got {bad}")


def run_siglip(args: argparse.Namespace) -> int:
    check_k_names(args.k)
    data = resolve_data(args)
    samples = select_rows(data.spec.load(data.data_root, data.split_name, args.qtypes), data, qtypes=args.qtypes,
                          seed=args.seed, limit=args.limit, per_qtype=args.per_qtype).samples
    config = {**vars(args), "split_name": data.split_name, "text_tokens": SIGLIP_TEXT_TOKENS}
    run_dir = open_run_dir(args, f"siglip_{job_tag()}", config)
    writer = RowWriter(run_dir / "scores.csv", resume=args.resume is not None, empty_header=SCORE_COLUMNS)
    scorer = load_siglip(args.model, args.batch_size)
    started = time.time()
    for number, sample in enumerate(samples, start=1):
        if sample.qid in writer.done_qids:
            continue
        writer.write(score_record(sample, frame_scores(scorer, sample.question, data.spec.frames(sample))))
        if number % 50 == 0 or number == len(samples):
            print(f"[{number}/{len(samples)}] {time.time() - started:.0f}s", flush=True)
    writer.close()
    with open(run_dir / "scores.csv", newline="") as handle:
        records = list(csv.DictReader(handle))
    lines = [f"siglip selector ({args.model}) on {data.split_name}: {len(records)} rows"]
    for k_name in args.k:
        rows = kept_rows_of_scores(records, k_name)
        write_kept(run_dir / f"kept_k{k_name}.csv", rows)
        lines.append(quality_line(f"kept_k{k_name}.csv", rows))
    write_report(run_dir, lines)
    return 0


# ------------------------------------------------------------------ cli

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    selectors = parser.add_subparsers(dest="selector", required=True)
    gate = selectors.add_parser("gate", help="a fitted gate applied to a gate_capture run")
    gate.add_argument("--capture", type=Path, required=True, help="gate_capture run dir (or its output root)")
    gate.add_argument("--gate-npz", type=Path, default=None, help="one gate_fit --save-gate npz for every row")
    gate.add_argument("--folds-dir", type=Path, default=None, help="gate_folds.py directory: held-out gate per row")
    add_output_args(gate.add_argument_group("run dir"))
    gate.set_defaults(run=run_gate)
    siglip = selectors.add_parser("siglip", help="SigLIP image-text similarity, top-k frames")
    add_data_args(siglip.add_argument_group("data"))
    rows = siglip.add_argument_group("rows")
    add_row_args(rows, limit=0, limit_help="rows after the class-interleaved order (0 = every row)")
    rows.add_argument("--per-qtype", type=int, default=0, help="n rows per task type instead of --limit")
    selector = siglip.add_argument_group("selector")
    selector.add_argument("--k", nargs="+", default=[EVIDENCE_K], help="frames kept: numbers and/or `evidence`")
    selector.add_argument("--model", default=SIGLIP_MODEL, help="SigLIP checkpoint (HF id or path)")
    selector.add_argument("--batch-size", type=int, default=64, help="images per forward")
    add_output_args(siglip.add_argument_group("run dir"))
    siglip.set_defaults(run=run_siglip)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    run = args.run
    del args.run                                         # the config.json holds flags, not the function
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
