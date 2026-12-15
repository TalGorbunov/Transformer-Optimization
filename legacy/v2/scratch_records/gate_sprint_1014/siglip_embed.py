#!/usr/bin/env python3
"""Sprint F6 (2026-10-14): SigLIP frame embeddings of a video split, written in the gate_capture.npz format
(X [n_frames, 1, 768] float16, layers = [0], the same qid / group / qtype / N / frame / is_evid / gold arrays), so
segment_stats.py scores VISION-side change points on exactly the frames and labels the LM-state captures used.

Rows follow gate_capture.py: the dataset spec's split, per-qtype stratified order, --limit rows per qtype, rows without
an evidence label skipped. Frames are read from disk at their stored resolution; SigLIP's own processor resizes to 224.
Usage:
  python siglip_embed.py --dataset vnbench --protocol planted --n-frames 64 --limit 100000 --out <dir>
  python siglip_embed.py --dataset herbench --protocol uniform --n-frames 256 --qtypes TSO SVA --limit 100 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.data import DATASETS, DEFAULT_DATASET, get_dataset, stratified_order  # noqa: E402

SIGLIP_ID = "google/siglip-base-patch16-224"     # the smallest SigLIP; 768-d pooled image embedding
BATCH_FRAMES = 64


def embed_frames(model: torch.nn.Module, processor, paths: List[str], device: torch.device) -> np.ndarray:
    """Pooled SigLIP image embeddings [len(paths), 768] as float16."""
    out = []
    for start in range(0, len(paths), BATCH_FRAMES):
        images = [Image.open(p).convert("RGB") for p in paths[start:start + BATCH_FRAMES]]
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.inference_mode():
            pooled = model(**inputs).pooler_output
        out.append(pooled.float().cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DEFAULT_DATASET, choices=sorted(DATASETS))
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--n-frames", type=int, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--qtypes", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=50, help="rows per qtype (gate_capture semantics)")
    ap.add_argument("--frame-set", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    spec = get_dataset(args.dataset)
    if args.frame_set is not None:
        spec.frame_set = args.frame_set
    data_root = args.data_root or Path(spec.default_root)
    split_name = spec.split_name(args.protocol or spec.protocols[0], args.n_frames, args.split)
    out = args.out / f"{time.strftime('%Y%m%d_%H%M%S')}_{os.environ.get('SLURM_JOB_ID', 'local')}"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import SiglipImageProcessor, SiglipVisionModel

    processor = SiglipImageProcessor.from_pretrained(SIGLIP_ID)
    model = SiglipVisionModel.from_pretrained(SIGLIP_ID).to(device).eval()
    X, qids, groups, qts, Ns, fidx, lab, golds = [], [], [], [], [], [], [], []
    all_samples = spec.load(data_root, split_name, args.qtypes)
    t0 = time.time()
    n_rows = 0
    for qtype in (args.qtypes or spec.qtypes):
        rows = stratified_order([s for s in all_samples if s.qtype == qtype], args.seed, key=spec.stratify_key)[: args.limit]
        for s in rows:
            if not spec.verify(s) or s.evidence is None:
                continue
            E = embed_frames(model, processor, list(s.frame_paths), device)
            for t in range(s.n_frames):
                X.append(E[t][None, :])
                qids.append(s.qid); groups.append(s.group); qts.append(qtype); Ns.append(s.n_frames); fidx.append(t)
                lab.append(int(t in s.evidence)); golds.append(s.answer)
            n_rows += 1
            if n_rows % 25 == 0:
                print(f"  {n_rows} rows, {len(X)} frames ({time.time() - t0:.0f}s)", flush=True)
    np.savez_compressed(out / "capture.npz", X=np.stack(X), qid=np.array(qids), group=np.array(groups), qtype=np.array(qts),
                        N=np.array(Ns), frame=np.array(fidx), is_evid=np.array(lab), gold=np.array(golds), layers=np.array([0]))
    (out / "meta.json").write_text(json.dumps({"arm": "siglip", "model": SIGLIP_ID, "dataset": spec.name, "split_name": split_name,
                                               "rows": n_rows, "frames": len(X), "hs_layers": [0]}, indent=1))
    (out / "config.json").write_text(json.dumps({**vars(args), "hs_layers": [0]}, indent=1, default=str))
    print(f"wrote {out}: {n_rows} rows, {len(X)} frames, {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
