# Gate sprint: 24 autonomous hours (drafted 2026-10-14, starts at Tal's OK = T+0)

Goal: fix the per-frame gate's measured shortcomings, in the order the later decisions depend on.
Scope of the 24 h: the measurement batch of the gate plan (`docs/GATE_DESIGN_2026-10-14.md`, section 4,
revised in conversation 2026-10-14 after the ICML retarget). Nothing here changes the headline rows.

Budget: GPU <= 9 GPU-hours (a100-public first, l40s-public overflow), CPU <= 10 jobs on `4h_0g`.
Nothing is submitted after T+20:00. RESULTS.md untouched. No commits. No artifact edits. `legacy/` untouched.

## What one OK covers

1. GPU cells A1-A3, B1, C1 and their `--limit 9` smokes (table below).
2. Code: `experiments/gate_fit.py` gains `--model {logistic,mlp}` and `--concat-layers L L L`;
   `experiments/evaluate.py` gains `--two-pass-extend` (rank-and-extend read, see C1);
   `core/backbones/qwen2_5_vl.py` gains `QWEN2_5_VL_3B` (the 32B pattern, all 36 layers as probe layers)
   with `tests/test_backbones.py` extended; two scratch scripts under `outputs/_scratch/gate_sprint_1014/`
   (kept-frame accounting, segmentation statistics). Every `core/` touch is followed by `tests/`.
3. Download `Qwen/Qwen2.5-VL-3B-Instruct` (~7.5 GB) into `~/.cache/huggingface`, nice'd on the login node (I/O).

## Cells

| id | cell | how | GPU-h | decides | prediction (pre-registered) | kill / switch rule |
|---|---|---|---|---|---|---|
| A1 | 28-layer capture, VNBench planted N=16, fenced_qfirst | `sbatch/gate_capture.sbatch`, `--hs-layers 1..28` (X = 12,600 x 28 x 3584 fp16 = 2.5 GB) | 0.5 | gate layer, early-exit depth | AUC plateau L18-24, drop >= 0.005 by L28 | L26-28 beats L20 by > 0.003 AUC -> deployment layer moves (STATE note) |
| A2 | question-blind control, VNBench planted N=16, fenced_qlast, layers 12/20/24 | same wrapper, `ARM=fenced_qlast` | 0.5 | the mechanism control on the main benchmark (never run) | AUC < 0.65 at every layer | AUC > 0.8 -> the "question-conditioned" claim is wrong on VNBench; flag loudly |
| A3 | MINERVA planted N=16 capture, fenced_qfirst, layers 12/20/24 (smoke first: never captured) | `DATASET=minerva PROTOCOL=planted N=16` | 1 (+0.2 smoke) | the relational row: per-qtype AUC incl. cause_and_effect / counterfactual / temporal_reasoning | >= 0.85 on counting / object / event rows; <= 0.75 on cause + counterfactual | if cause rows >= 0.85 the relational problem is a paragraph, not a cell |
| B1 | Qwen2.5-VL-3B fenced-slot capture, VNBench planted N=16, all 36 layers | new spec + same wrapper, `BACKBONE=qwen2.5-vl-3b` | 2 (+0.2 smoke) | Q2: does the 7B state matter | best 3B layer within 0.02 AUC of the 7B | within 0.02 -> the size row is "any question-conditioned VLM state" |
| C1 | rank-and-extend kill test, 300 rows VNBench planted N=64, fold A rows behind fit B, probe ranking | `evaluate.py --two-pass --two-pass-extend` (min 4 events, stop after 2 unchanged answers, cap 16) | 2 (+0.3 smoke) | whether the gate can be threshold-free | within 2 points of the thresholded two-pass 0.866 at N=64 | < 0.83 pooled -> label-free gate is out for ICML; report per task + reads per question either way |
| D1 | union fit, leave-one-dataset-out (VNBench planted N=16+64 + HERBench native uniform N16-64 captures) | `gate_fit.py --train-runs ... --test-runs ...` (existing flags) | CPU | whether one threshold crosses datasets once labels are pooled | pooled-0.5 threshold gives per-dataset specificity within 0.05 of in-domain | else: "calibration is dataset-bound" stays in the limitations |
| D2 | function class: logistic vs MLP(256, early stop) vs concat 12+20+24, LOTO on VNBench N=16 | new flags | CPU | is the probe the limit | MLP <= +0.005 AUC pooled; concat +0.00 to +0.01 on picture tasks | MLP > +0.01 pooled -> the head gets a cell in week 3 |
| D3 | kept-frame accounting + leak curve from `s4_method/.../twopass_*` eval.csv | scratch script | CPU | the pipeline-level N-invariance claim (paper table) | false frames/question linear in N; accuracy vs leaked frames monotone | none (measurement) |
| D4 | segmentation statistics on existing captures: adjacent cosine distance of pool (HERBench) / slot (VNBench) states, per-video z-cut, cap m; needle isolation rate, M/N, HERBench interval overlap; z in {1,2,3}, m in {4,8} | scratch script | CPU | whether the event unit gets its GPU cell next week | needle isolation >= 0.9 at N=64 with M/N <= 0.5 for some (z, m) | else the 1 s merge stays and is stated as VNBench-specific; SigLIP features are the follow-up |
| E1 | CPU fits from A1 (28 layers, 2-fold by haystack), A2 (control), A3 (5-fold by video, per qtype), B1 (36 layers, LOTO at the best) | `gate_fit.py` | CPU | tables for A1-A3, B1 | as above | |

## Timeline (T+0 = OK)

| window | work | waits on |
|---|---|---|
| T+0:00-0:30 | STATE.md sprint entry; `preflight.sh`; `unset DRY_RUN`; start the 3B download in the background | |
| T+0:30-1:30 | DRY_RUN + submit A1, A2; A3 smoke (`--limit 9`, 2h_2g) then A3; `verify_submit.sh` on each | |
| T+0:30-3:00 | code: gate_fit `--model`, `--concat-layers`; test; submit D1, D2 (4h_0g) | |
| T+3:00-4:30 | D3 accounting script -> `s4_method/LEAK_CURVE.md` | |
| T+4:30-6:30 | D4 segmentation script -> `s2_gate/SEGMENT_STATS.md` | |
| T+6:30-11:00 | code: evaluate `--two-pass-extend`; tiny-model test; DRY_RUN; 9-row smoke (2h_2g) | |
| T+8:00-9:30 | collect A1-A3; E1 fits; tables `s2_gate/LAYER_SWEEP.md`, `QLAST_CONTROL.md`, `minerva/.../s2_gate/PROBE.md` | A1-A3 |
| T+9:00-10:00 | 3B spec + tests; B1 smoke then B1 | download |
| T+11:00-13:30 | C1 (300 rows) | smoke |
| T+13:30-18:00 | collect B1 (CPU fits), C1, D1-D4; all tables | |
| T+18:00-22:00 | STATE.md entries per cell with job ids; sprint results section appended to `docs/GATE_DESIGN_2026-10-14.md`; morning report | |
| T+22:00-24:00 | buffer: reruns of NODE_FAIL / hiccup jobs only; nothing new | |

Monitoring: a wakeup every 20-30 min while jobs run (`squeue`, `sacct`, log tails); no job extended without
checking the node; a MISSING line from `verify_submit.sh` means `scancel`. If the login session is reaped
(4 h idle rule), resume with `claude --resume b5884b31-4e0f-4d93-a55c-dbb14f57dafe` and read this file +
STATE.md: every cell is idempotent and every run dir is timestamped.

## Guardrails (from CLAUDE.md and the sbatch-submit skill)

`--time` on every GPU submit; no comma inside `--export`; `--exclude=n317` on rtx6k; 4h_0g at `--mem` <= 16G;
count FREE QOS slots before a batch; smokes before the never-run cells (A3, B1, C1); `tests/` after every
`core/` edit; `outputs/_scratch/` for smokes; INDEX.md untouched until a run is canonical (none here).

## Deliverable at T+24

`outputs/scaleup/STATE.md` entry "[2026-10-15] gate sprint" with one line per cell (job id, run dir, number,
prediction met or not), the five tables above, the sprint-results section in the design brief, and a one-screen
report: which shortcomings moved (layer, calibration, head, relational row, size, threshold-free, unit) and the
week-3 plan that follows from the kill rules.
