"""core — the method: a frozen vision-language model reads a sequence of N frames in two forwards.

  fence   (forward 1) every frame is encoded in its own block (block-diagonal attention + per-block
          position reset) with the question in the shared prefix: each frame's end token is a
          question-conditioned verdict on that frame alone. core.fence (dense, masked) and
          core.fastpath (batched, mask-free; the same computation) implement it.
  gate    a logistic probe on that end-token state (layer 20 on Qwen2.5-VL-7B), fitted on evidence
          labels by experiments/gate_fit.py and applied by experiments/evaluate.py --gate-npz.
  read    (forward 2) the kept frames, packed, in the dataset's official layout; the frozen model
          decodes the answer. Nothing is trained.

Modules (tests/ pins each on CPU):
  constants   benchmark vocabulary + mask/model constants
  backbones/  the backbone seam (Qwen2.5-VL 3B/7B/32B, InternVL3.5-8B, Gemma-3-12B): delimiters, blocks, positions;
              runtime.py loads the frozen 4-bit model and gives layer / position accessors
  data/       the dataset seam (MMReD, HERBench, MINERVA, VNBench): rows, frames, evidence labels, scoring, flip
              pairs (mmred_flips.py); video_prep.py is the preparation-only side
  fence       block masks, position reset, slot positions, hook plumbing, cache-free decoding
  fastpath    the batched fenced forward (prefix cache + per-block batch + tail over the kept blocks)
  method      the reads built on them: dense fenced forward, gate application, the two-pass read
  attention   the attention photograph on any backbone (answer-row weights per layer and head)
  constrained generation held to the dataset's answer form (--readout constrained)
  mmred       the official MMReD benchmark: rows, frames, gold recomputation, evidence rules
  prompt      the paper's prompt (verbatim), message layouts, answer parsing
  metrics     bootstrap and Wilson intervals
"""
__version__ = "3.0.0"
