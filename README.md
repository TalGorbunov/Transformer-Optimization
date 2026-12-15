# Transformer-Optimization — why a frozen VLM loses the evidence as frames grow, and a gate that fixes the read

MSc thesis code, Tal Gorbunov, 2026. Paper target: ICML 2027. The repo was restructured in place in December 2026
(branch `restructure-2026-12`; every step and its proof: `outputs/restructure/STATE.md`). Earlier states are frozen
under `legacy/`.

## The problem and the method

A frozen vision-language model (Qwen2.5-VL-7B, 4-bit) answers a question about a sequence of N frames. Under joint
attention the evidence frames compete with every other frame: their share of the answer row's attention falls with
N, one frame's influence on the answer falls with N, and accuracy collapses. The backbone stays frozen and nothing
is trained except a per-frame linear probe:

1. **Fence (forward 1).** Every frame is encoded in its own attention block (block-diagonal mask + per-block
   position reset) with the question visible in the shared prefix. No frame sees another frame, so each frame's
   end-of-frame state is a question-conditioned verdict on that frame alone. `core/fence.py` (dense, masked) and
   `core/fastpath.py` (batched, mask-free) are the same computation.
2. **Gate.** A logistic probe on that state (layer 20 on the 7B), fitted on evidence labels
   (`experiments/gate_capture.py`, `gate_fit.py`), decides which frames are evidence for the question.
3. **Read (forward 2).** The kept frames are read again, packed, in the dataset's official layout by the same
   frozen model (`experiments/evaluate.py --arm gated --fast --two-pass`; `core/method.py`).

The mechanism is measured with two instruments: the attention photograph (`experiments/probe_attention.py`,
`share_law_fit.py`) and the single-frame flip test (`experiments/probe_hahn.py`, `diag_fit.py alpha`).

Benchmarks: the **official MMReD** (HF `ef1e43ce/mmred`, frames from the authors' renderer at native resolution,
their prompt verbatim; train on sequence lengths ≤ 16, test up to 128) and **VNBench** (needles inserted in real
video); HERBench lite and MINERVA are secondary. Backbones behind `core/backbones/`: Qwen2.5-VL 3B / 7B / 32B,
InternVL3.5-8B, Gemma-3-12B.

The paper's experiment cells, their canonical runs and one-line results:
[outputs/mechanism/INDEX.md](outputs/mechanism/INDEX.md).

## Layout

```
core/          the method: constants · prompt · fence · fastpath · method · attention · constrained · metrics ·
               mmred, and two seams: backbones/ (models) and data/ (datasets). tests/ pin each on CPU
experiments/   one file per experiment (evaluate, gate_capture / gate_fit / gate_folds, select_frames,
               probe_attention, probe_hahn, prepare_data / prepare_video), fits and tables, figs/
sbatch/        SLURM wrappers + lib/common.sh; mechanism/ = the chain runner and the paper's cell files
tests/         CPU tests + golden/ (run outputs of a tiny random model, compared byte for byte)
checkpoints/   README.md = the stable-name → run-dir record of the trained-checkpoint era
data/          symlinks to /rg (mmred_hf = the official benchmark; vnbench, herbench_v2, minerva)
outputs/       run dirs; INDEX.md / STATE.md / CAMPAIGN_BRIEF.md per group are tracked
docs/          paper plan, prior art, framing audits, design notes, archive/
legacy/        frozen code: pre-July-2026 (top level), v1 (carrier era), v2 (paper state 2026-10-20: trainer,
               adapters), v3 (the tree before the 2026-12 restructure). An ARCHIVE_MAP.md in each
RESULTS.md     append-only research log
```

## Quickstart

```bash
source .venv/bin/activate                                   # Python 3.11: model stack + official `mmred` + `core`
python tests/test_fence.py                                  # one CPU test file; the suite: sbatch/tests.sbatch
SLURM_SUBMIT_DIR=$PWD DRY_RUN=1 bash sbatch/evaluate.sbatch # print a wrapper's command line; creates nothing
bash sbatch/mechanism/status.sh                             # what is running: wrapper, cell file, step, log
```
On the cluster everything goes through `sbatch/` and the `sbatch-submit` skill (`.claude/skills/sbatch-submit/`);
[CLAUDE.md](CLAUDE.md) §3 has the non-negotiable rules.

## Reproducibility contract

- Every number in [RESULTS.md](RESULTS.md) traces to a run dir on disk; each `outputs/<group>/INDEX.md` names the
  canonical run of every experiment.
- Each experiment's docstring names the logged anchor it must reproduce; each run dir's `config.json` records the
  flags and the git sha.
- `tests/golden/` holds the outputs of `evaluate.py`, `gate_capture.py` and the two probes on a tiny random model;
  the golden tests compare bytes, so a refactor that changes a row is caught on CPU.
- `sbatch/parity*.sbatch` run the same rows through `legacy/v3` and the root on one GPU in one job (stored anchors
  cannot be matched row for row across GPU types in bf16).
- `tests/test_fence.py` pins the mask and position reset against the frozen implementations; `tests/test_prompt.py`
  pins the prompt byte for byte against the benchmark authors' inference script; `tests/test_mmred.py` demands
  100 % gold parity over all 24 question types.
- Results from before the official benchmark (park-generator data, the carrier / scratchpad method, LoRA readers)
  are reproducible from `legacy/` and labelled as legacy in the log.
