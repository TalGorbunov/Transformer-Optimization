# MECHANISM — state log (append-only, newest last)

Brief: `outputs/mechanism/CAMPAIGN_BRIEF.md`. One entry before and after every job (job id, run dir, verdict);
each cell's verdict is written against its band.

## 2026-12-08 — campaign opened

Pre-authorised by Tal (2026-12-08), every cell of the brief's table including GPU submission. Dependencies:
B1 needs nothing; B2, B3, C1, C2 need R8; M1–M4 need R10 + R11 (`outputs/restructure/STATE.md`).

The "band" column of the brief is the agent's reading of the plan: the plan states each cell's "changes the claim
if" rule; the band is its complement plus the stored anchors. A verdict is `in band`, `changes the claim` (stop
and report) or `inconclusive` (with the reason).

## Cells

| cell | status | jobs | run dirs | verdict |
|---|---|---|---|---|
| S0 | pending | | | |
| M1 | blocked on R10 + R11 | | | |
| M2 | blocked on R10 + R11 | | | |
| M3 | blocked on R10 + R11 | | | |
| M4 | blocked on R10 + R11 | | | |
| B1 | training (3 seeds) | 344030 smoke; 344086-88 train; 344089 eval smoke | `outputs/mechanism/b1_lora/` | |
| B2 | blocked on R8 | | | |
| B3 | blocked on R8 | | | |
| C1 | blocked on R8 | | | |
| C2 | blocked on R8 | | | |

## Log

### 2026-12-08 B1 smoke — submitted
- Wrappers written: `sbatch/mechanism/b1_train.sbatch` (`legacy/v2/experiments/train.py --no-fence --layout paper`,
  configs seq_len_8 + seq_len_16: the two training configs that have a val split) and
  `sbatch/mechanism/b1_eval.sbatch` (`legacy/v2/experiments/evaluate.py --adapter … --arm plain`, NLIST chained).
- Dry-run of the trainer printed the intended command. Side effect: the dry-run staged four splits into the login
  node's `$TMPDIR/mmred/images/` (seq_len_{8,16}_{train,val}; `stage_split` runs before `run_logged`). Left in
  place; later dry-runs use `STAGE=0`.
- Cluster change found at submit: sbatch now rejects jobs without a fixed node count ("Athena proportional
  resources: specify a fixed --nodes count"). Every submit from here on carries `--nodes=1` (skill update queued
  for R15).
- Preflight 20:13: every GPU on every partition busy; all QOS slots free.
- **Job 344030** `b1_train` smoke: `-p l40s-shared,l40s-public,rtx6k-shared --exclude=n317 --qos=2h_2g
  --time=01:30:00`, `LIMIT=40 EPOCHS=1 VAL_LIMIT=20`, run dir `outputs/_scratch/b1_train_smoke/<stamp>_paper_nofence_none`.
  Purpose: the trainer still runs from `legacy/v2` in today's `.venv`, and the seconds per train row (sizes the
  full cell: 9,600 train rows per epoch).

### 2026-12-08 B1 smoke — GREEN (job 344030, n321, 00:40:22)
- Run dir `outputs/_scratch/b1_train_smoke/20261208_202308_paper_nofence_none/`: 80 train rows + 20 val rows, one
  epoch in 629 s, train_loss 0.302, val_acc 0.150 (majority 0.050), adapter saved. The trainer runs from
  `legacy/v2` in today's `.venv` (peft 0.17.1) unchanged.
- **Cost recalibration.** About 7 s per train row (N = 8 and N = 16 mixed, gradient checkpointing, L40S). The two
  configs with a val split hold 9,600 train rows, so one full epoch is about 19 GPU-h; the P2 recipe (5 epochs,
  all rows) would be about 95 GPU-h per seed, 280 for three seeds, and does not fit the 4-day QOS wall. The plan
  estimated 30–60 GPU-h for the whole cell including evaluation.
- **Decision (agent, logged as a budget deviation).** Each seed trains on **2,400 rows per config (4,800 rows =
  half of the train data), 3 epochs**, `VAL_LIMIT=200`: 1,800 optimiser steps, about 30 GPU-h per seed, about 90
  for the three, three val points per seed. The adapter is saved at every improving epoch. Rule for the verdict:
  if val accuracy is still rising at epoch 3, B1 is reported `inconclusive (undertrained)` and not `in band`
  (the "hard-task ceilings undertrained" trap of June).

### 2026-12-08 B1 full cell — training submitted
- **Jobs 344086 / 344087 / 344088** `b1_train_s{0,1,2}`: `-p l40s-shared,l40s-public,h200-shared --qos=4d_1g
  --time=40:00:00`, `SEED={0,1,2} LIMIT=2400 EPOCHS=3 VAL_LIMIT=200`, run dirs
  `outputs/mechanism/b1_lora/train/seed{0,1,2}/<stamp>_paper_nofence_none/`. Preflight: 4d_1g 8 free slots, 3 used.
- **Job 344089** `b1_eval_smoke`: the smoke adapter through `legacy/v2/experiments/evaluate.py --adapter … --arm
  plain` on seq_len_8 test, 20 rows (`2h_2g`, 01:30:00) -> `outputs/_scratch/b1_eval_smoke/`. The full evaluation
  (test 8–128, all 1,200 rows per split, per seed) is submitted when the adapters exist and this smoke is green.

### 2026-12-08 B1 — training started; eval smoke GREEN (job 344089, n307, 00:30:07)
- 344086 (seed 0) started 21:13 on n322; 344087 / 344088 (seeds 1, 2) started 21:32 on n321.
- Eval smoke run dir `outputs/_scratch/b1_eval_smoke/seq_len_8_test/20261208_210527_faithful/`: the smoke adapter
  loads through `legacy/v2/experiments/evaluate.py --adapter … --arm plain`, 20 rows, parse_fail 0, 8/20 = 0.400
  (an 80-row adapter; the number means nothing, the pipeline works). The full evaluation waits for the adapters.

### 2026-12-09 07:40 R8 + R9 committed (`19c6e5a`, `852aa3b`): B2, B3, C1, C2 unblocked; S0 (readers) submitted
- **How the unblocked cells run** (decided here, from the stored runs' configs and the cost of a python start):
  - One python process per job: `sbatch/mechanism/chain.sbatch` + `sbatch/lib/run_chain.py` run the commands of a
    cell file (`sbatch/mechanism/cells/<cell>.txt`) one after another. A python start costs 5–16 min on the loaded
    `/home` (restructure log, job 344568) and the four cells are about a hundred short runs. `--reuse-model` loads
    a backbone once per job; each command gets a fresh copy of the processor, and a forward-hook count guards the
    model between commands. S0 checks the reuse: the first command (fresh load) is repeated as the last one and
    the two `eval.csv` must be equal row for row.
  - Every "which frames are read" variant goes through one read path, `evaluate --two-pass --arm plain --kept-from
    <qid,kept csv>`: O and the C2 position modes read the stored oracle kept sets
    (`outputs/scaleup/*/qwen2.5-vl-7b/s4_method/.../twopass_oracle/*/eval.csv`), G reads kept sets that a new
    `experiments/select_frames.py` writes by applying fold gates to a `gate_capture` of the test cell, and B2 reads
    the SigLIP top-k sets the same script writes. The scan does not depend on the gate, so one capture per cell
    serves every fold seed. S0 checks this route against the in-scan gate (`--gate-npz`) on the same rows.
  - VNBench cells use the stored protocol: planted, `--frame-set native --max-pixels 151200`, frames read from /rg.
- **S0 readers** (`cells/s0_readers.txt`, 17 commands, Qwen-7B): P, T, E, in-scan gated two-pass, `gate_capture
  --fast --hs-layers 20`, `--kept-from` in the four position modes (VNBench N=64, MMReD seq8 / seq64); run dirs
  under `outputs/_scratch/mechanism_s0/readers/`. Job id below.
