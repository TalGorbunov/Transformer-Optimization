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
| S0 | readers, 32B, selectors, constrained readout: green; M instruments: next | 345419, 345420, 345489, 345897 | `outputs/_scratch/mechanism_s0/` | green so far |
| M1 | done | 346246, 346247, 346254 | `outputs/mechanism/m1/` | in band: every type with fillers follows the k/N share form (e^s 1.79 needle, 0.99-1.18 counting); gated filler mass 0 at every N |
| M2 | done (VNBench rerun at one tile) | 346248; 347347 | `outputs/mechanism/m2/` | MMReD: in band (needle e^s 2.4-2.5 at modules 21 / 26, counting 0.94). VNBench: share falls with N as the law says, but **the preference is far from the 7B's** (e^s 0.98-1.21 at five modules against 1.94): **changes the claim; Tal accepted the rewording 2026-12-10** (the law's form holds on both backbones, the preference constant is backbone- and dataset-specific); all-36-module photograph 349471: largest e^s 1.33 (module 13), no hidden peak |
| M3 | done: N = 8..128 on three arms (gated N = 128: 346253, landed 2026-12-11; needle alpha 0.02 under the gate, table `m3/ALPHA_N8-128_gated.md`) | 346249, 346250, 349480; 346253 | `outputs/mechanism/m3/` | **changed the claim; Tal accepted the rewording 2026-12-09** (influence falls with N on every type; the gate removes the N dependence; a decay in the count remains under the gate). With N = 128: plain alpha 0.60 needle, 0.99 / 0.68 counting, 0.45 first_at_room, every interval above 0; table `m3/ALPHA_N8-128.md`. Caveat found: on the counting types the flip moves the answer state only 1.0-1.6 times a control edit |
| M4 | done | 346251, 347349; 346252 cancelled; 347348 | `outputs/mechanism/m4/` | in band on both: Qwen plain alpha 0.02-0.31 (9 of 9 intervals above 0), gated within 0.07 of 0; InternVL (one tile) plain alpha 0.05-0.22 at module 21 (8 of 9 intervals above 0), gated within 0.08 of 0 |
| B1 | done (3-epoch and 8-epoch adapters, 3 seeds each, full test splits) | 344086-88 train; 345502-04 preview; 349460 + 350146-47 train 8 epochs (349458-59 preempted three times on n321, resubmitted); 349462 / 64 / 66 + 349467-69 eval 3 epochs; 354175-78 + 354938-39 eval 8 epochs | `outputs/mechanism/b1_lora/` | **changes the claim (2026-12-14, 8-epoch adapters, not undertrained by the rule of 2026-12-10): the lift does not collapse at N >= 32.** LoRA 0.874 / 0.784 / 0.638 / 0.542 / 0.481 at seq 8..128; LoRA - P +0.36 -> +0.26; above G at every N. What holds: the fall with N stays (0.39 from seq 8 to 128; on the fixed-k types 0.30, the frozen model's own 0.30, against 0.01 for the oracle read). Reported to Tal 2026-12-11 (3 epochs) and 2026-12-14 |
| B2 | done | 345543; 345783, 346341 | `outputs/mechanism/b2/` | in band: SigLIP top-k below G on both (VNBench N=64 0.69-0.73 vs 0.868; MMReD seq 64 0.30-0.32 vs 0.446, seq 8 0.507-0.528 vs 0.560: nearest row 3.1 points below) |
| B3 | done | 345474; 345475-76; 346141-43 | `outputs/mechanism/b3/` | in band on both: VNBench 0.864 -> 0.758 (paired N8 - N128 +0.057 [0.019, 0.095]); MMReD (constrained readout) 0.665 -> 0.344, the 7B 0.552 -> 0.250 |
| C1 | done | 345490 (T/E); 345539-42, 346351, 346442, 347187 | `outputs/mechanism/c1/` | in band on all four: G - P +0.151 / +0.192 (VNBench N=64 / 128), +0.045 / +0.162 (MMReD seq 8 / 64), every interval excludes 0 |
| C2 | done | 345491-93, 346584 | `outputs/mechanism/c2/` | in band on all three: far - P +0.151 of O - P +0.161 (VNBench N=64); MMReD seq 64 far - P +0.250 of O - P +0.228 |
| E1 | done (extension, Tal 2026-12-11) | 351684-85 (S0), 351698-99, 351700, 351701-03 | `outputs/mechanism/e1_readers/` | no band: 32B behind the gate +0.03-0.10 over the 7B; LoRA behind the gate above LoRA on every frame from N = 16 |
| E2 | done (extension, Tal 2026-12-11) | 351684 (S0), 351700 | `outputs/mechanism/e2_rules/` | no band: first / last rule lifts trigger types to 0.98 (oracle sets) and 0.81-0.90 (gate sets) at every N |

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

### 2026-12-09 07:00 R8 + R9 committed (`19c6e5a`, `852aa3b`): B2, B3, C1, C2 unblocked; S0 (readers) submitted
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
- **Job 345419** `s0_readers` (`-p a100-public,l40s-public,l40s-shared,rtx6k-shared --exclude=n317 --qos=2h_2g
  --time=02:00:00`; started 06:59 on n308, A100). Code = commit `b5d6f69`.
- **Job 345420** `s0_b3` (`cells/s0_b3.txt`, Qwen2.5-VL-32B plain: VNBench N=8 / 64 / 128, MMReD seq 8 / 32 / 64 /
  128, 2–12 rows each; `-p l40s-public,l40s-shared,h200-shared,a100-public --qos=2h_2g --time=02:00:00 --mem=64G`):
  does the 32B load through the root `evaluate.py`, seconds per row, and which N fit the card. Run dirs under
  `outputs/_scratch/mechanism_s0/b3/`. Started 07:00 on n308 (an A100, 40 GB: the long prompts of the probe may not fit it).

### 2026-12-09 07:07 C1 — gate fits submitted (CPU); selector code written, its test queued
- New code (untracked until its test is green, so the smokes above run on a clean tree):
  `experiments/select_frames.py` (`gate`: `core.method.LinearGate` applied to a `gate_capture` run, one gate or a
  fold directory; `siglip`: SigLIP image–text cosine top-k, k = `evidence` / 4 / 8, text through the checkpoint's own
  `tokenizer.json` because `sentencepiece` is not installed and nothing is installed in this campaign),
  `experiments/gate_folds.py` (group folds, the rule of `gate_fit.py --folds`), `experiments/_gate_common.py`,
  `tests/test_select_frames.py`. **Job 345439** `pb_select_test` (cpu-amd) runs the test.
- `sbatch/lib/run_chain.py` gained file patterns (a command can name the run dir an earlier command made) and a
  `.chain_done` marker per finished command (a resubmitted cell runs what is left).
- **C1 design** (the brief's "gate_fit 5-fold by group × 3 fold seeds", made concrete):
  - VNBench: gates are fitted on the stored planted N=16 capture
    (`outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/native_mp151200/planted_N16/fenced_qfirst/20261011_100157_175646`,
    1,350 rows, 150 haystacks), 5 folds by haystack × seeds 0, 1, 2 = 15 gates; a test row at N=64 / 128 is read
    behind the gate that never saw its haystack. One G run per seed covers every row.
  - MMReD: the gate trains on the seq_len_16 TRAIN capture (`outputs/diag/gate/N16_train/fenced_qfirst/20261014_232234_182110`,
    1,200 questions) and is read on the test split, so no test row needs holding out; each seed's gate is fitted on
    a random 4/5 of the training questions (fold 0 of that seed's deal). Three gates = the spread of the fit.
  - Each cell also gets the stored gates through the same route as an anchor (VNBench `gate_L20_fit{A,B}` on the
    other half's rows; MMReD `gate_L20_seq16train`): stored G 0.866 (N=64) and 0.562 (seq 8).
- **Jobs 345441** `c1_gates_vn` (15 gates -> `outputs/mechanism/c1/gates/vnbench/seed{0,1,2}/`) and **345442 / 345443 /
  345444** `c1_gates_mm{0,1,2}` (one gate each -> `outputs/mechanism/c1/gates/mmred/seed{0,1,2}/fold0.npz`), cpu-amd
  `4h_0g`, 4 cores, 16G.

### 2026-12-09 07:22 S0 (32B) — GREEN (job 345420, n308, A100 40 GB, 00:19:50); B3 full cell submitted
- `cells/s0_b3.txt`: 7/7 commands ran. The 32B loads through the root `evaluate.py` (first command 772 s including
  imports and the load; the six after it 30–75 s each on the reused model), no parse failure, and every probe fits
  the 40 GB card, including MMReD seq_len_128 (41,875 tokens: the brief's "may not fit" does not apply).
  Seconds per row, from the command times: VNBench N=64 about 9, N=128 about 17; MMReD seq 8 / 32 / 64 / 128 about
  3.5 / 8 / 15 / 33. The accuracies of 2–12 rows mean nothing. Run dirs `outputs/_scratch/mechanism_s0/b3/`.
- **B3 full cell** (plain arm, VNBench 50 rows per task = 450 per N, MMReD 20 rows per type = 480 per N; about
  13 GPU-h): `-p a100-public,l40s-public,l40s-shared,h200-shared --mem=64G`, code = this commit's parent chain (`git_sha` in each config.json).
  - **Job 345474** `b3_vnbench` (`cells/b3_vnbench.txt`, N = 8, 16, 32, 64, 128; `12h_4g`, 07:00:00) ->
    `outputs/mechanism/b3/vnbench/planted_N<N>/`
  - **Job 345475** `b3_mmred_short` (`cells/b3_mmred_short.txt`, seq 8, 16, 32, 64; `12h_4g`, 06:30:00) ->
    `outputs/mechanism/b3/mmred/seq_len_<N>/`
  - **Job 345476** `b3_mmred_128` (`cells/b3_mmred_128.txt`; `24h_1g`, 07:00:00) -> `outputs/mechanism/b3/mmred/seq_len_128/`
  Band: the 32B also falls with N. Changes the claim if: the 32B is flat in N.

### 2026-12-09 07:29 S0 readers — GREEN (job 345419, n308, A100, 00:25:36); C2 and the T / E rows submitted; selector smoke queued
- `cells/s0_readers.txt`: 17/17 commands. Per command after the first (644 s with imports and the model load):
  12–100 s. **Model reuse is clean**: the first command (fresh load) and its repeat as the last one give the same
  `eval.csv` byte for byte (9 rows), and so do the two in-scan gated runs (18 rows); no command left a hook.
- Seconds per row read off the command times (7B, A100): VNBench N=64 plain about 5, in-scan gated two-pass about
  5, `gate_capture --fast` about 4, a `--kept-from` read about 1 in every position mode; MMReD seq 8 plain about
  1, seq 64 capture about 8, `--kept-from` packed about 2 and far-question about 5 (the geometry read decodes
  without a key cache). The cell budgets below use these.
- **The CPU partition is starved** (`cpu-amd`: lowest priority tier; at 07:27 54 jobs pending, none running, the
  oldest since 02:29; CPU-only jobs are refused on every other partition). The CPU jobs 345439 and 345441–345444
  were cancelled before they started. CPU work now rides along GPU jobs that run anyway (`chain.sbatch` knob
  `SIDE`: a background command on the job's spare cores, `CUDA_VISIBLE_DEVICES` emptied, log
  `logs/<job>-<id>.side.out`): no GPU is requested for CPU work.
- Code committed as `877a438` (selectors, gate folds, C1 / C2 cell files); every job below runs it.
- **Job 345489** `s0_select` (`cells/s0_select.txt`, `-p a100-public --qos=2h_2g --time=02:00:00 --mem=64G`):
  `tests/test_select_frames.py`; the stored gate applied to the smoke's N=64 capture and read with `--kept-from`
  (must equal the smoke's in-scan run: same `kept`, same `raw`); SigLIP top-k on VNBench N=8 and MMReD seq 8 and
  one read each. Run dirs `outputs/_scratch/mechanism_s0/select/`. Side task: the restructure's R10 CPU suite.
  **C1's P / O / capture / G chains are submitted when this is green.**
- **C2** (oracle kept sets of the stored oracle runs, three position layouts each; the packed + adjacent corner
  is C1's O), about 8 GPU-h:
  - **Job 345491** `c2_vnbench_N64` (`cells/c2_vnbench.txt`, N=64; `-p a100-public --qos=24h_1g --time=03:30:00`;
    side task: the restructure's R11 draft suite, first check run) -> `outputs/mechanism/c2/vnbench_N64/<mode>/`
  - **Job 345492** `c2_vnbench_N128` (N=128; `-p a100-public,l40s-public,l40s-shared --qos=24h_1g
    --time=03:30:00`) -> `outputs/mechanism/c2/vnbench_N128/<mode>/`
  - **Job 345493** `c2_mmred_seq64` (`cells/c2_mmred.txt`, N=64; `--qos=24h_4g --time=08:00:00 --mem=80G`; side
    task: the three MMReD gates of C1 -> `outputs/mechanism/c1/gates/mmred/seed{0,1,2}/fold0.npz`) ->
    `outputs/mechanism/c2/mmred_seq64/<mode>/`
  Band: the far question alone does not reproduce the plain loss. Changes the claim if it does.
- **C1, T and E rows**: **Job 345490** `c1_te` (`cells/c1_te.txt`; `--qos=24h_1g --time=03:00:00 --mem=64G`; side
  task: the 15 VNBench fold gates of C1 -> `outputs/mechanism/c1/gates/vnbench/seed{0,1,2}/`) ->
  `outputs/mechanism/c1/{vnbench,mmred_seq8,mmred_seq64}/{T,E}/`.
- Preflight at submit: 2h_2g 3 free, 24h_1g 3 free (one B3 job on it), 24h_4g 3 free; 12h_4g full (R10's A/B and
  two B3 jobs). All five pend on Resources / Priority (GPUs busy again).

### 2026-12-09 07:34 B1 — epoch 1 of 3 done on every seed; an early look at the epoch-1 adapters is queued
- Trainers 344086 / 344087 / 344088 after their first epoch (about 9.5 h each): train loss 0.091 / 0.089 / 0.091,
  **val accuracy 0.645 / 0.570 / 0.635** (200 val rows of seq 8 + 16; the frozen plain model reads seq 8 test at
  0.515). Two more epochs to go (the 40 h wall holds about 28.5 h).
- The epoch-1 adapters were copied aside (`outputs/mechanism/b1_lora/adapters_ep0/seed{0,1,2}`; the trainer
  overwrites its `adapter/` when a later epoch improves) and are read on a subset as an early warning, not as
  the cell's result: **jobs 345502 / 345503 / 345504** `b1_prev_s{0,1,2}` (`b1_eval.sbatch`, test seq 8 / 32 / 64 / 128,
  the first 240 rows of the class-interleaved order, `--qos=4d_1g --time=04:30:00`) ->
  `outputs/mechanism/b1_lora/eval_ep0_preview/seed{0,1,2}/seq_len_<N>_test/`. If these adapters already hold at
  N >= 32, that is the cell's "changes the claim" column and is reported at once. The full evaluation (all 1,200
  rows, the final adapters) follows when training ends.

### 2026-12-09 07:57 S0 selectors — GREEN (job 345489, n313, 00:26:15); C1 chains and B2 (VNBench) submitted
- `cells/s0_select.txt`: 7/7. `tests/test_select_frames.py` ALL OK. **The gate route equals the in-scan gate**:
  the stored gate applied to the smoke's N=64 capture keeps the same frames as `evaluate --gate-npz` on all 18 rows,
  and the `--kept-from` read gives the same `raw` on all 18. So G through one capture + `select_frames gate` is
  the stored method's G.
- SigLIP selector runs (text through the checkpoint's `tokenizer.json`): on 9 VNBench N=8 rows top-k at the row's own
  k finds the exact needle set on 8 (the needles are inserted images; a full-cell number, not this one, decides B2);
  on 6 MMReD seq 8 rows 3. Run dirs `outputs/_scratch/mechanism_s0/select/`.
- **C1 chains** (`cells/c1_vnbench.txt` / `c1_mmred.txt`: P, O, capture, select stored + three seeds, four G reads;
  about 23 GPU-h), `-p a100-public,l40s-public,l40s-shared`:
  - **Job 345539** `c1_vnbench_N64` (`24h_4g`, 08:00:00) -> `outputs/mechanism/c1/vnbench_N64/`
  - **Job 345540** `c1_vnbench_N128` (`24h_4g`, 12:00:00) -> `outputs/mechanism/c1/vnbench_N128/`
  - **Job 345541** `c1_mmred_seq8` (`4d_1g`, 04:00:00) -> `outputs/mechanism/c1/mmred_seq8/`
  - **Job 345542** `c1_mmred_seq64` (`4d_1g`, 10:30:00) -> `outputs/mechanism/c1/mmred_seq64/`
  The gates they read are being fitted by the side tasks of 345490 (VNBench: 12 of 15 done) and 345493 (MMReD);
  a chain that reaches its select step before a gate exists fails that step and its G reads only, and a resubmit
  runs what is left.
- **B2**: **job 345543** `b2_vnbench` (`cells/b2_vnbench.txt`, 20 commands; `72h_8g`, 12:00:00) ->
  `outputs/mechanism/b2/vnbench/planted_N<N>/{select,kevidence,k4,k8}/`. `b2_mmred` waits for a free QOS slot.
- Slots at submit: 24h_4g 2 free, 4d_1g 2 free, 72h_8g 1 free; 12h_4g and 24h_1g full.

### 2026-12-09 08:17 HOLD — restructure step R10 failed its GPU proof; reported to Tal (see outputs/restructure/STATE.md)
- R10's A/B is outside the plan's 2e-3 rule in two heads of the last layer (L27 h7, h9); L12–L24 and every
  share-law quantity agree. Per the brief this stops the sequence and is reported instead of continuing.
- **M1–M4 stay blocked** (they need R10 + R11). Their cell files exist as drafts (`cells/m1_*.txt`, untracked).
- Nothing new is submitted until Tal answers. Jobs already running are independent of R10 (they use the committed
  code of `877a438`: evaluate, gate_capture, select_frames) and are left to finish; their outcomes are logged here
  as they land: B1 trainers 344086–88 and the epoch-1 preview 345502–04; B3 345474–76; C2 345491–93; C1 T / E
  345490 and the chains 345539–42; B2 (VNBench) 345543.
- Not yet submitted, waiting: `b2_mmred` (cell file ready), the B1 full evaluation (after training), any resubmit
  of a chain that hits its wall.

### 2026-12-09 10:17 landed (bookkeeping during the HOLD): C2 on VNBench, C1's T / E, the VNBench gate folds
- **C2 VNBench, 345491 (N=64) and 345492 (N=128): CHAIN PASSED 3/3 each. In band** (far-question alone does not
  reproduce the plain loss). Oracle kept sets (exact set on every row), frozen two-pass read, three position modes:

  | cell | rows | packed-far-question | spread-adjacent-question | original | run dirs |
  |---|---|---|---|---|---|
  | N=64 | 1,344 | 0.868 [0.850, 0.886] | 0.840 [0.820, 0.860] | 0.830 [0.810, 0.850] | `outputs/mechanism/c2/vnbench_N64/<mode>/` |
  | N=128 | 1,198 | 0.870 [0.851, 0.889] | 0.835 [0.815, 0.855] | 0.831 [0.810, 0.852] | `outputs/mechanism/c2/vnbench_N128/<mode>/` |

  Stored references at N=64: plain 0.717, packed oracle 0.877. Moving the question far costs about 1 point of the
  16-point plain loss; original frame positions cost 3 to 4. Paired intervals against C1's O and P follow when the
  C1 chains land (`decomposition_table.py`). MMReD seq64 (345493) is still running.
- **C1 T / E, 345490: CHAIN PASSED 6/6.** T (question alone) / E (evidence frames only):
  VNBench 0.250 (338/1350) / 0.880 (1188/1350); MMReD seq8 0.189 (227/1200) / 0.640 (731/1142);
  MMReD seq64 0.128 (153/1200) / 0.513 (614/1198). Run dirs `outputs/mechanism/c1/{vnbench,mmred_seq8,mmred_seq64}/{T,E}/`.
- Side task of 345490: the 15 VNBench gate fits (3 seeds x 5 folds) finished, exit 0
  (`outputs/mechanism/c1/gates/vnbench/seed{0,1,2}/`).
- Still running at this time: B1 trainers 344086-88 and previews 345502-04; B3 345474-76; C2 MMReD 345493;
  C1 chains 345539-42; B2 VNBench 345543. Nothing new submitted (HOLD stands).

### 2026-12-09 10:37 HOLD lifted for Part B submissions (Tal: "yes submit the held jobs"); R10 gets a direct check first
- R10: Tal chose the direct check (`outputs/restructure/STATE.md`). M1–M4 stay blocked until it is read.
- **B2 VNBench (345543) so far, 19 of 20 commands: in band** (SigLIP top-k clearly below G; stored G at N=64 0.866,
  plain 0.717). Accuracy at k = evidence / 4 / 8: N=8 0.766 / 0.783 / 0.838; N=16 0.744 / 0.720 / 0.739;
  N=32 0.731 / 0.700 / 0.730; N=64 0.720 / 0.690 / 0.726; N=128 0.720 / 0.705 / (running). The selector finds the
  exact needle set on 0.82 (N=8) to 0.73 (N=128) of the rows at k = evidence. Run dirs
  `outputs/mechanism/b2/vnbench/planted_N<N>/{select,kevidence,k4,k8}/`.
- Slots now: 2h_2g 3 free (2 GPUs), 12h_4g 1, 24h_1g 3; 24h_4g, 4d_1g, 72h_8g full.
- To submit now: `b2_mmred` (24h_1g). The B1 full evaluation waits for the trainers (epoch 2 of 3 running).
- 10:42 **Job 345783** `b2_mmred` submitted (`cells/b2_mmred.txt`, a100-public, 24h_1g, 10:00:00; dry-run read, command
  line verified) -> `outputs/mechanism/b2/mmred/seq_len_<N>/{select,kevidence,k4,k8}/`.

### 2026-12-09 10:43 landed: B2 VNBench complete (in band); B1 preview seed 0; B3 partial — **B3 on MMReD is not a valid reading (report to Tal)**
- **B2 VNBench, 345543: CHAIN PASSED 20/20** (2:40). Last cell N=128 k=8: 0.731 (876/1198). In band at every N
  (table in the entry above; SigLIP top-k = plain's level at N >= 16, 14 points under the stored G at N=64).
- **B1 preview** (epoch-1 adapters, 240 rows per split; a preview, not the cell): seed 0 (345502, COMPLETED 3:02)
  seq 8 / 32 / 64 / 128 = 0.725 / 0.458 / 0.392 / 0.246; seed 1 so far 0.696 / 0.308 / 0.171; seed 2 so far
  0.725 / 0.446 / 0.333. Frozen plain on the full splits: seq 8 0.515. Direction: in band (lift at 8, collapse
  from 32). Run dirs `outputs/mechanism/b1_lora/eval_ep0_preview/seed{s}/seq_len_<N>_test/`.
- **C1 so far**: VNBench N=64 P 0.717 (964/1344), O 0.879 (1181/1344); MMReD seq8 P 0.515, O 0.634, G_stored 0.562,
  G_seed0 0.564, G_seed1 0.552 (1,200 rows each). Paired intervals when the chains finish.
- **B3 VNBench (345474), 4 of 5 done, valid**: 32B plain, 450 rows per N: N=8 0.864 [0.831, 0.896], N=16 0.853,
  N=32 0.813, N=64 0.811 [0.773, 0.847]; every output parses (a bare letter). N=128 running.
- **B3 MMReD (345475: seq 8 / 16 / 32 done, 64 running; 345476: seq 128 running): the number is an answer-format
  artefact.** Face value: 0.327 / 0.354 / 0.383, i.e. rising with N, which is the cell's "changes the claim if"
  column (flat in N) and is below the 7B on the same 480 seq-8 rows (0.525). Cause, from eval.csv: on 324 / 275 /
  250 of the 480 rows the 32B does not answer in the paper's JSON form but starts reasoning aloud ("To determine
  ..., let's analyze ... step by step") and is cut at evaluate's 24-token budget before any answer (accuracy 0.05
  to 0.14 on those rows; an answer field appears in 2 / 4 / 8 of them). Ten task types score 0.00 at seq 8 for
  this reason (crowded_room: 7B 0.70, 32B 0.00). On the rows where it does answer directly (156 / 205 / 230) it
  scores 0.910 / 0.712 / 0.643, but that subset changes with N, so it is not a clean curve either.
  **Not a finding about scale; not rerun without Tal's word** (a longer --max-new-tokens or a forced answer prefix
  is a protocol change against the 7B's rows). The two running MMReD jobs are left to finish as the 24-token record.

### 2026-12-09 11:26 B3 on MMReD: Tal's decision — add a constrained readout and rerun ("yes add the constrained readout and rerun b3 mmred")
- Why the readout: we already send the paper's prompt byte for byte, but the official inference
  (`data/mmred_hf/upstream_repo/scripts/openai_server_inference.py`) also holds every non-thinking model's output to
  a JSON schema per answer type (`guided_json`: room | int | person; temperature 0; 50 tokens). The 7B follows the
  format unaided (1,200 / 1,200 outputs parse at seq 8); the 32B does not.
- What it is (`evaluate.py --readout constrained`, labelled addition): the assistant turn opens with the answer
  prefix `{ "answer": "`, and every generated token must keep the text an allowed answer of the row's `atype`
  (one of the six rooms | an integer of up to 3 digits | one of the people or Nobody), then `" }`. New:
  `core/constrained.py`, `AnswerForm` in `core/data/base.py`, MMReD's three forms, `tests/test_constrained.py`,
  two run-dir goldens. The default readout is unchanged (both `model.generate` calls go through one helper; the
  existing evaluate goldens are the proof). Unfenced reads only; run dirs carry `_constrained`.
- Drafted in `outputs/restructure/draft/readout` (= the working tree + R11's files + the readout), because it
  touches files R11 also touches; it is committed after R11. Model-free tests pass (login node, torch stubbed).
- **Smoke: job 345897** `s0_b3c` (a100-public, 2h_2g, 01:59:00, --mem=64G; runs the draft tree): `cells/s0_b3c.txt`
  = one row per type at seq 8 on the 32B and on the 7B -> `outputs/_scratch/mechanism_s0/b3c/<backbone>/`. Side
  task: `GOLDEN_UPDATE=1` for `test_evaluate_golden`, then the draft's CPU suite without `test_probe_golden`
  (its goldens are R11's job, 345859). Green = every raw is prefix + an allowed answer, 0 parse failures, the
  golden diff is the two new scenario dirs only, suite green.
- Full rerun after the smoke and the commit: `cells/b3c_mmred_short.txt` + `b3c_mmred_128.txt` (32B, the same 480
  rows per N) and `b3c_mmred_7b.txt` (the 7B on the same rows, the like-for-like control) ->
  `outputs/mechanism/b3/mmred_constrained/<backbone>/seq_len_<N>/`.
- 11:51 **Smoke 345897 GREEN** (COMPLETED 0:24:48, n306). Chain 2/2: the 32B (671 s with its load) and the 7B (42 s), 24
  rows each, `parse_fail=0`; every raw is `{ "answer": "<allowed value>" }` for the row's type (rooms, people or
  Nobody, digits). Accuracy on these 24 first-class rows (not a result): 32B 13/24, 7B 10/24. Side task: golden
  regeneration then the suite, TESTS PASSED 23/23 (`test_constrained` included); golden diff against the working
  tree = the two new scenario dirs only, so the default readout's 30 run-dir goldens did not move.
  Run dirs `outputs/_scratch/mechanism_s0/b3c/<backbone>/`. Commit waits for R11 (345859, running).

### 2026-12-09 11:56 R11 and the constrained readout committed; B3 rerun submitted; C1 (two cells), B3 VNBench landed
- Code: R11 `fe7a6bf`, the constrained readout `b9be7f0` (labelled addition; proofs in its commit message). M1–M4
  are unblocked.
- **B3 rerun on MMReD, constrained readout** (dry-runs read; command lines verified by the waiter):
  - **Job 346141** `b3c_mmred_short` (32B, seq 8 / 16 / 32 / 64; a100-public, 12h_4g, 06:30:00, --mem=64G)
  - **Job 346142** `b3c_mmred_128` (32B, seq 128; 24h_1g, 07:00:00, --mem=64G)
  - **Job 346143** `b3c_mmred_7b` (7B on the same 480 rows per N, seq 8..128; 12h_4g, 06:00:00, --mem=64G). Side
    task: the whole CPU suite on the tree as committed (R11 + Part B + readout).
  - Run dirs `outputs/mechanism/b3/mmred_constrained/<backbone>/seq_len_<N>/`.
- **C1 VNBench N=64 (345539, CHAIN PASSED 11/11) and MMReD seq8 (345541, 11/11): both in band** (the interval of
  G − P excludes 0). Table `outputs/mechanism/c1/DECOMPOSITION_partial.md` (cells file `c1/cells_done.tsv`):

  | cell | T | E | P | O | G (4 gate fits: mean, min–max) | G − P (paired) | O − P | G − O |
  |---|---|---|---|---|---|---|---|---|
  | VNBench N=64 (1,344) | 0.250 | 0.880 | 0.717 | 0.879 | 0.868 (0.868–0.869) | +0.151 [+0.130, +0.173] | +0.161 [+0.140, +0.184] | −0.011 [−0.016, −0.005] |
  | MMReD seq 8 (1,200) | 0.189 | 0.640 | 0.515 | 0.634 | 0.560 (0.552–0.564) | +0.045 [+0.016, +0.072] | +0.119 [+0.093, +0.145] | −0.074 [−0.092, −0.058] |

  Stored anchors reproduced (VNBench P 0.717, O 0.877 -> 0.879, G 0.866 -> 0.868; MMReD P 0.515, O 0.63, G 0.56).
  E and O agree row for row on MMReD (1,142 shared rows, difference exactly 0): the evidence-only read and the
  oracle two-pass read are the same prompt. The gate fits barely move G (VNBench 0.868–0.869; MMReD 0.552–0.564).
  So far of the other two cells: VNBench N=128 P 0.688, O 0.891; MMReD seq64 P 0.285, O 0.512.
- **B3 VNBench (345474, CHAIN PASSED 5/5): in band, weakly.** 32B plain, 450 rows per N:
  0.864 / 0.853 / 0.813 / 0.811 / 0.758 at N = 8 / 16 / 32 / 64 / 128. `outputs/mechanism/b3/SCALE_vnbench.md`:
  paired on the rows two N share (the 50-per-task draw differs with N: 392 shared for 8 vs 64, 263 for 8 vs 128)
  N8 − N64 +0.028 [−0.003, +0.061] (includes 0), N8 − N128 +0.057 [+0.019, +0.095] (excludes 0). The 32B falls
  with N, by about half of what the 7B loses (full splits: 0.84 -> 0.69), and the fall is only resolved at N=128
  with this row count. Not flat; but "scale does not fix it" should be worded as "scale halves it". A same-qid
  7B column is still to be added to the table.
- **C2 MMReD seq64 (345493), first mode**: packed-far-question 0.535 (642/1200) against O 0.512 and P 0.285:
  the far question does not reproduce the plain loss here either. Two modes still running.
- **B2 MMReD (345783), seq 8**: SigLIP top-k 0.507 (k = evidence) / 0.528 (k=4) / 0.515 (k=8 = all frames = plain)
  against G 0.560: 3 to 5 points under G at seq 8. Longer N running; the cell's rule is "within ~2 points of G".
- **B1 preview complete** (345502-04): seq 8 / 32 / 64 / 128 = seed 0 0.725 / 0.458 / 0.392 / 0.246; seed 1
  0.696 / 0.308 / 0.171 / 0.175; seed 2 0.725 / 0.446 / 0.333 / 0.237 (240 rows each; epoch-1 adapters).

### 2026-12-09 11:58 S0 for the M instruments — submitted
- **Job 346153** `s0_m` (a100-public, 2h_2g, 01:45:00; `cells/s0_m.txt`; dry-run read) ->
  `outputs/_scratch/mechanism_s0/m/{m1_plain,m1_gated,m3_generic,m4_qwen,m4_internvl,m2_vnbench_plain,m2_vnbench_gated,m2_mmred_plain}/`.
  Eight tiny runs at N = 8: the photograph on the six MMReD types (plain, gated), generic flips on three types
  without a legacy protocol, video ablation pairs on Qwen-7B and InternVL3.5, the photograph on InternVL3.5.
  Green = every run writes rows; gated photographs show filler mass 0; the flip probes measure pairs on every
  type / task asked. InternVL depth mapping: modules 15 21 26 31 35, hidden states 21 26 36.

### 2026-12-09 12:05 B3 free-generation jobs finished (the 24-token record; MMReD rows are the answer-format artefact)
- 345474 `b3_vnbench` COMPLETED 3:29:52 (5/5); 345475 `b3_mmred_short` COMPLETED 4:38:45 (4/4); 345476
  `b3_mmred_128` COMPLETED 4:37:35 (1/1; 41.9 K tokens fit the A100, no `too_long`).
- 32B on MMReD under free generation, 480 rows per N (not a reading of scale, see the entry of 10:40):

  | seq | accuracy | starts with the JSON answer (its accuracy) | reasons aloud first |
  |---|---|---|---|
  | 8 | 0.327 | 156 (0.910) | 324 |
  | 16 | 0.354 | 205 (0.712) | 275 |
  | 32 | 0.383 | 230 (0.643) | 250 |
  | 64 | 0.358 | 217 (0.576) | 263 |
  | 128 | 0.217 | 215 (0.460) | 265 |

  Run dirs `outputs/mechanism/b3/mmred/seq_len_<N>/`. The constrained rerun (346141-43) replaces these rows.

### 2026-12-09 12:28 S0 for the M instruments GREEN (346153); M1–M4 submitted
- **Job 346153** `s0_m` COMPLETED 0:26:08 on n313, CHAIN PASSED 8/8. Every instrument wrote rows:
  - photograph, six MMReD types (Qwen-7B): plain and gated; gated filler mass 0.0000 at every layer and type.
  - photograph on InternVL3.5 (rows through `core.attention`): VNBench plain / gated (gated filler 0.0000), MMReD
    plain (L26: needle 0.14, fillers 0.39 on char_at_frame at N=8).
  - generic flips (first_at_room, crowd_count, rooms_visited): 3 pairs each, render canary 72/72.
  - video ablation pairs: 9 of 9 tasks give a pair on Qwen-7B and on InternVL3.5.
- A caveat the smoke shows for M1's reading: for the whole-video types (rooms_visited, who_spend, and first_at_room
  rows whose labels cover every frame) k = N, so there is no filler mass and the (s, C) fit is not identified;
  first_at_room also has k = 0 rows (gold Nobody). For those types the testable form is the per-frame share
  (frame mass / N, from `block_mass.csv`) against N; the k/N fit proper is for char_at_frame, steps_in_room and
  crowd_count. To be handled in the M1 table, stated there.
- Slots at submit: 12h_4g 1, 24h_1g 2, 24h_4g 1, 4d_1g 4, 72h_8g 1 free = nine jobs, one per slot. a100-public has
  ~250 pending jobs of other users, so the seven A100 jobs go to `-p a100-public,l40s-public,l40s-shared`.
  Cell files committed (`4aeaa7d`); every dry-run read.

  | job | cell file | partition, QOS, wall | run dirs under `outputs/mechanism/` |
  |---|---|---|---|
  | 346246 | `m1_plain` (30 runs: 6 types x N = 8..128) | a100/l40s, 12h_4g, 04:00 | `m1/photo/<type>/planted_N<N>/plain/` |
  | 346247 | `m1_gated` (24 runs: N = 8..64) | a100/l40s, 24h_1g, 05:00 | `m1/photo/<type>/planted_N<N>/gated/` |
  | 346254 | `m1_gated_N128` (6 runs) | h200-shared --mem=96G, 72h_8g, 06:00 | same, N = 128 |
  | 346248 | `m2_internvl` (VNBench plain N = 8..128, gated N = 16 / 64; MMReD plain 8..64, two types) | a100/l40s, 24h_1g, 05:00 | `m2/photo/{vnbench,mmred/<type>}/planted_N<N>/<arm>/` |
  | 346249 | `m3_short` (seq 8 / 16 / 32; five types, 30 pairs, three arms) | a100/l40s, 24h_4g, 06:00 | `m3/hahn/seq_len_<N>/` |
  | 346250 | `m3_N64` | a100/l40s, 4d_1g, 08:00 | `m3/hahn/seq_len_64/` |
  | 346253 | `m3_N128` | h200-shared --mem=96G, 4d_1g, 14:00 | `m3/hahn/seq_len_128/` |
  | 346251 | `m4_qwen` (VNBench N = 8..128, 20 pairs per task, plain + gated) | a100/l40s, 4d_1g, 12:00 | `m4/hahn/qwen2.5-vl-7b/planted_N<N>/` |
  | 346252 | `m4_internvl` (N = 8..64 plain + gated; N = 128 plain only) | a100/l40s, 4d_1g, 12:00 | `m4/hahn/internvl3.5-8b/planted_N<N>/` |

  The two H200 jobs queue behind ten pending jobs of other users on its one node. If they have not started by
  tomorrow morning, N = 128 falls back to the unfenced arms on an A100 and the gated N = 128 rows are reported pending.

### 2026-12-09 13:05 MY ERROR: a code commit broke the reads of chains that were already running; B2 MMReD resubmitted
- **What happened.** 345783 `b2_mmred` ended FAILED 2:21:16: CHAIN PASSED 9/20, commands 7, 8, 10–12, 14–16, 18–20
  failed in 0 s with `ImportError: cannot import name 'READOUTS' from 'core.method'`. A chain is one python process:
  it keeps the modules it imported at its start and re-reads each script file per command. At 11:55 I committed the
  constrained readout (`b9be7f0`) into the working tree that these jobs run from; the new `evaluate.py` then
  asked the process's old `core.method` for a name it does not have. I knew this hazard for draft trees and did
  not apply it to the working tree.
- **What is and is not affected.** No number is wrong: a command either ran entirely on the code the process loaded
  at its start, or it failed at import before reading a row (R10 and R11 touched no file these chains run; the
  only changed script they re-read is `evaluate.py`, and it fails immediately). Lost: wall-clock only.
  - `b2_mmred`: its five selections and four reads (seq 8 all three k, seq 16 k = evidence) are done; 11 reads were not run.
  - Still running from before 11:55, and due to fail their remaining `evaluate.py` commands the same way:
    345540 `c1_vnbench_N128` (its four G reads), 345542 `c1_mmred_seq64` (its four G reads), 345493
    `c2_mmred_seq64` (its last position mode). Their running commands (capture, selections, the read in flight)
    are valid. Each is resubmitted when it ends; the done markers make a resubmit run only what is missing.
  - Started after 11:55, on the new code throughout, unaffected: the B3 rerun (346141-43) and the M jobs (346246-54).
- **Resubmitted: job 346341** `b2_mmred` (a100/l40s, 24h_1g, 06:00:00): the same cell file; the nine finished
  commands carry `.chain_done`. Its reads run on `b9be7f0`+, whose default readout is byte-equal to the code the
  first nine ran on (the evaluate goldens).
- **Rule from now on:** nothing under `core/`, `experiments/` or `sbatch/lib/` is committed to the working tree
  while a chain started before the commit is running. R12 stays a draft for that reason. A code snapshot per job
  (a detached, sparse git worktree on the node) would remove the hazard; proposed, not built.
- B2 MMReD so far: seq 8 k = evidence / 4 / 8 = 0.507 / 0.528 / 0.515; seq 16 k = evidence 0.427.
- B3 rerun so far (constrained readout, the same 480 rows, parse_fail 0): 32B seq 8 / 16 = 0.665 / 0.554;
  7B 0.552 / 0.425 (7B free generation on the same seq-8 rows: 0.525).
- M1: 22 of 30 plain runs and 20 of 24 gated runs done after 35 minutes.
- 13:10 345540 `c1_vnbench_N128` ended as predicted: CHAIN PASSED 7/11 (P, O, the capture and the four selections done;
  the four G reads failed at import). **Resubmitted: job 346351** (a100/l40s, 24h_4g, 03:00:00, N=128): only the four G
  reads are left; the seven finished commands carry their done markers.

### 2026-12-09 14:03 landed: C1 VNBench N=128 (in band); M1 plain + gated up to N=64 (in band); c1_mmred_seq64 resubmitted
- **C1 VNBench N=128, 346351 (the resubmit): CHAIN PASSED 11/11, 0:46:10. In band.** P 0.688, O 0.891, G 0.880
  (four gate fits 0.879–0.881), 1,198 rows. Paired: G − P +0.192 [+0.168, +0.217], O − P +0.203 [+0.178, +0.228],
  G − O −0.011 [−0.016, −0.005]. The gain grows from N=64 (+0.151) to N=128 (+0.192) because plain falls and the
  gated read does not. Table `outputs/mechanism/c1/DECOMPOSITION_partial.md`.
- 345542 `c1_mmred_seq64` ended as predicted (CHAIN PASSED 7/11: P, O, capture, selections; the four G reads
  failed at import). **Resubmitted: job 346442** (a100/l40s, 24h_4g, 04:00:00, N=64) for the four G reads.
- **M1, 346246 `m1_plain` (30/30, 1:09:33) and 346247 `m1_gated` (24/24, 0:44:31): in band** for N = 8..128
  plain and N = 8..64 gated (N=128 gated, 346254, still pending on the H200). `experiments/share_law_fit.py` per
  type -> `outputs/mechanism/m1/SHARE_LAW_<type>.md`. At L20, the needle share of the frame mass, measured / law
  k e^s / (k e^s + N − k), 20 rows per N:

  | type | e^s (frame-share fit) | N=8 | N=16 | N=32 | N=64 | N=128 |
  |---|---|---|---|---|---|---|
  | char_at_frame (k = 1) | 1.79 | 0.203 / 0.204 | 0.097 / 0.107 | 0.070 / 0.055 | 0.038 / 0.028 | 0.014 / 0.014 |
  | steps_in_room (k = the count) | 1.06 | 0.453 / 0.408 | 0.405 / 0.401 | 0.262 / 0.293 | 0.207 / 0.221 | 0.219 / 0.206 |
  | crowd_count | 1.18 | 0.295 / 0.295 | 0.257 / 0.298 | 0.230 / 0.222 | 0.259 / 0.256 | 0.286 / 0.247 |
  | first_at_room | 0.99 | 0.431 / 0.430 | 0.599 / 0.605 | 0.619 / 0.606 | 0.582 / 0.572 | 0.597 / 0.626 |
  | who_spend | 1.11 | 0.852 / 0.860 | 0.699 / 0.678 | 0.668 / 0.714 | 0.663 / 0.653 | 0.637 / 0.637 |

  - Every type with fillers follows the k/N share form (per-N means within 0.04 of the law). The needle type has
    the per-frame preference of the VNBench photograph (1.79 against 1.94 there); the counting and aggregation
    types have a preference near 1 (0.99–1.18): the answer row weighs an evidence frame like any other frame, so
    the evidence share is k/N almost exactly. That is the new content of M1.
  - char_at_frame: needle mass 0.076 -> 0.006 over N = 8 -> 128. On the counting types k grows with N, so the total
    evidence mass does not fall; the share per evidence frame does (the k/N form says so).
  - Gated: filler mass 0 at every layer and type; the evidence share is flat in N (char_at_frame 0.477 at N=16,
    0.470 at N=64).
  - rooms_visited has k = N on every row (no fillers): the fit is degenerate, as the smoke said; its per-frame
    share against N goes into the M1 table from `block_mass.csv`.
  - The three-group form with a constant C does not fit (the rest of the prompt takes a fixed fraction, 0.55–0.75,
    not a fixed number of filler-equivalents), as on VNBench in week 3.
- Home quota (Tal, 14:00): 314 G of 300 G soft / 330 G hard. pip cache purged (7 G). The 14 `*.moved-20260921`
  originals (60 G) re-checked against their /rg copies (every file present at the same size, sampled md5 equal);
  my delete was denied by permissions, the command was handed to Tal. This campaign's outputs are 2.8 G.
- Job 346437 `vnbench_smoke` in the queue is not this campaign's (not submitted from this session); left alone.

### 2026-12-09 15:04 C2 MMReD seq64: two of three modes landed (in band so far); resubmitted for the third
- 345493 `c2_mmred_seq64` ended as predicted: CHAIN PASSED 2/3 (7:32:17); the third mode failed at import.
  packed-far-question 0.535 (642/1200), spread-adjacent-question 0.521 (625/1200); references from C1: packed
  oracle O 0.512, plain P 0.285. Neither moving the question far nor spreading the frames to their original
  positions costs anything on MMReD at seq 64 (both are at or above the packed read): **in band so far**. The
  reads take 3.5–4 h each (cache-free decoding with mapped positions).
- **Resubmitted: job 346584** `c2_mmred_seq64` (l40s, 24h_4g, 06:00:00, --mem=80G, N=64) for the `original` mode only.
- 346254 `m1_gated_N128` started on the H200 (14:59). 346253 `m3_N128` still pending there.

### 2026-12-09 16:30 landed: B3 MMReD rerun (in band), M1 complete (in band), M3 N = 8..64 (**changes the claim: stop and report**), M4 Qwen 4 of 5 N (in band so far), M2 (MMReD in band; **VNBench ran at the wrong resolution mode, my error**)
- **B3 MMReD, constrained readout: 346141 (4/4, 3:43:12), 346142 (1/1, 4:15:29), 346143 (5/5, 4:04:12). In band.**
  Plain, 480 rows per seq_len (the same rows for both backbones), parse_fail 0 everywhere. Table
  `outputs/mechanism/b3/SCALE_mmred_constrained.md` (cells `cells_mmred_constrained.tsv`):

  | seq_len | 32B | 7B | 32B − 7B (paired, 480 rows) |
  |---|---|---|---|
  | 8 | 0.665 [0.621, 0.706] | 0.552 [0.508, 0.598] | +0.113 [+0.067, +0.158] |
  | 16 | 0.554 [0.508, 0.598] | 0.425 [0.381, 0.469] | +0.129 [+0.081, +0.177] |
  | 32 | 0.483 [0.442, 0.527] | 0.367 [0.325, 0.410] | +0.117 [+0.071, +0.163] |
  | 64 | 0.465 [0.421, 0.508] | 0.317 [0.275, 0.358] | +0.148 [+0.104, +0.194] |
  | 128 | 0.344 [0.302, 0.388] | 0.250 [0.210, 0.290] | +0.094 [+0.048, +0.140] |

  The 32B falls with N as the 7B does (−0.32 against −0.30 from seq 8 to 128); scale adds a constant 0.09–0.15.
  Run dirs `outputs/mechanism/b3/mmred_constrained/<backbone>/seq_len_<N>/`. The free-generation rows of 345475-76
  stay as the record of the answer-format artefact.
  - Side task of 346143: the full CPU suite on the committed tree (HEAD at submit), `TESTS PASSED 24/24`.
- **M1, 346254 `m1_gated_N128` (H200, 6/6, 0:47:07): M1 complete, in band.** Gated filler mass 0.0000 at N = 128 on
  all six types; the needle's gated evidence share is flat (char_at_frame 0.485 / 0.477 / 0.471 / 0.470 / 0.470 at
  N = 8..128, L20). `SHARE_LAW_<type>.md` rebuilt with `--gated-n-list 16 64 128`. Still to add: the per-frame
  share against N for the k = N type (rooms_visited) from `block_mass.csv`.
- **M3, 346249 `m3_short` (3/3, 2:49:17) and 346250 `m3_N64` (1/1, 3:05:40); N = 128 (346253) still pending on the
  H200. Lands in the "changes the claim if" column (counting exponent differs in size from the needle's).**
  Table `outputs/mechanism/m3/ALPHA_N8-64.md` (`diag_fit.py alpha`, 30 pairs per type and N). L20, answer position:

  | type | plain α | qfirst α | gated α |
  |---|---|---|---|
  | char_at_frame (needle, k = 1) | 0.46 [0.34, 0.59] | 0.90 [0.64, 1.15] | 0.02 [−0.05, 0.07] |
  | steps_in_room | 1.08 [0.80, 1.20] | 1.09 [0.99, 1.17] | 0.79 [0.57, 1.31] |
  | crowd_count | 0.78 [0.57, 0.89] | 0.81 [0.63, 1.04] | 0.63 [0.51, 0.79] |
  | rooms_visited (k = N) | 0.78 [0.56, 0.96] | 0.94 [0.56, 1.11] | 0.58 [0.52, 0.67] |
  | first_at_room | 0.45 [0.27, 0.65] | 0.40 [0.25, 0.51] | 0.65 [0.56, 0.84] |

  - The needle reproduces the anchors on the new code (plain 0.43–0.47, qfirst 0.77, gated 0.02).
  - Sign: the same on every type (influence falls with N on plain and qfirst). Size: the counting types fall about
    twice as fast as the needle (0.78–1.08 against 0.46; steps_in_room's interval does not overlap the needle's),
    and the gated arm is not flat on them (0.58–0.79).
  - Why, from the same pairs (per-pair regression log dnorm = a − x log N − y log count, L20; scratch analysis, the
    script is in the table file): on these types the count grows with N (median 2.5 → 13 over N = 8 → 64).

    | type | arm | exponent in N (count held) | exponent in the count (N held) |
    |---|---|---|---|
    | steps_in_room | plain | 0.73 [0.53, 0.91] | 0.09 [−0.05, 0.23] |
    | steps_in_room | gated | −0.02 [−0.07, 0.02] | 0.69 [0.66, 0.73] |
    | crowd_count | plain | 0.43 [0.27, 0.60] | 0.22 [0.07, 0.36] |
    | crowd_count | gated | −0.06 [−0.16, 0.04] | 0.77 [0.64, 0.91] |
    | rooms_visited (gate hides nothing) | gated | 0.61 [0.51, 0.71] | 0.05 [−0.12, 0.21] |

    Under the gate the dependence on N is gone on the counting types too (−0.02, −0.06); what remains is a decay in
    the number of frames shown (0.7–0.8), the k-wall of the earlier campaigns. On plain the decay is in N.
  - What it changes: the paper cannot say "the counting exponent matches the needle's". It can say: influence falls
    with N on every type; the gate removes the dependence on N on every type; on growing-count types a decay in the
    count remains under the gate. **Reported to Tal; no new submissions until their word.**
- **M4 Qwen, 346251 `m4_qwen`: CHAIN PASSED 4/5 (3:40:32), N = 8, 16, 32, 128 done. In band so far.** Table
  `outputs/mechanism/m4/ALPHA_qwen_partial.md`. L20, answer position, 20 pairs per task and N: plain α positive on
  all nine tasks (retrieval 0.02 / 0.06 / 0.14, ordering 0.13–0.24, counting 0.23–0.29; ret_edit1's interval is
  [0.00, 0.03], the weakest), gated α within ±0.06 of 0 on all nine with intervals that include 0. Here the count
  is fixed (≤ 6 needles), and the gate is flat, which agrees with M3's reading.
  - N = 64 FAILED after 6 of 9 tasks: `AssertionError: [video9812_cnt_insert1] edited frame 61 is byte-identical`.
    The control member replaces a filler by the nearest unused pool frame, and on this video that frame is the same
    picture (a still passage). Not a probe error in the measured pairs; the probe stops instead of skipping the
    row. The legacy probe has the same assertion. Partial run dir `planted_N64/20261209_132938_346251` (not in the
    fit). Fix planned, not written yet: skip such a row on ablation pairs.
- **M2, 346248 `m2_internvl` (15/15, 3:26:03).**
  - MMReD (valid: 256 tokens per frame, 20 rows per type and N, N = 8..64): **in band.** Frame-share fit, e^s per
    module 15 / 21 / 26 / 31 / 35: char_at_frame 1.11 / 2.41 / 2.49 / 1.38 / 1.24 (the 7B: 1.79 at L20), share
    0.25 → 0.15 → 0.063 → 0.047 at module 21; steps_in_room 0.93 / 0.94 / 0.97 / 0.74 / 0.94 (the 7B: 1.06).
    Needle-preferring heads sit in module 26 (h24, h20, h26: per-frame ratio 5–9).
  - **VNBench: not a valid reading (my error in the cell file).** `probe_attention.py` and `probe_hahn.py` have no
    `--res` flag, so InternVL ran with the processor's dynamic tiling (3 to 13 tiles = 772 to 3,340 tokens per
    frame) and not the one-tile mode (`--res lo`, 256 tokens per frame) of every stored InternVL evaluation.
    Consequences: 146 of 180 rows skipped as too long at N = 32 and 64, all 180 at N = 128; the rows that ran are
    not the intended configuration. For the record, what the tiled runs show: share falls like k/N
    (0.36 / 0.19 / 0.087 / 0.043 at module 21) with e^s 0.96–1.06 at every module and no needle-preferring head
    (best head 1.4 at N = 8). If the one-tile rerun shows the same, M2 lands in "preference far from the 7B's".
    `outputs/mechanism/m2/SHARE_LAW_vnbench.md` holds the tiled fit (labelled here as not valid).
  - The same flaw was in 346252 `m4_internvl` (N = 8 done in 1:44, N = 16 running): **cancelled at 16:22**. Its
    N = 8 run dir stays as a tiled record.
  - Fix planned, not written yet: `--res` on both probes (through `bb.set_resolution`, as `evaluate.py`). Reruns to
    submit after Tal's word: M2 VNBench and M4 InternVL at `--res lo`, M4 Qwen N = 64.

### 2026-12-09 16:32 Tal's decision on the M3 stop and the reruns ("yes to both, accept the reworded claim and submit the reruns")
- **M3 claim, as accepted:** influence falls with N on every type; the gate removes the dependence on N on every
  type; on growing-count types a decay in the count remains under the gate. The sentence "the counting exponent
  matches the needle's" is dropped. N = 128 (346253) is added when the H200 frees.
- **Reruns authorised:** M2 VNBench and M4 InternVL at `--res lo`, M4 Qwen N = 64. Order of work: the two probe
  changes (`--res`; skip a row whose ablation member is a null edit) are written in a draft tree and smoked from
  it; they are committed only after the chains started before the commit have ended (346341, 346442, 346584);
  the reruns are submitted from the committed tree.

### 2026-12-09 16:50 the two probe changes drafted; S0 (`--res`) submitted from the draft tree
- Draft tree `outputs/restructure/draft/probe_res/` (HEAD `e18169f` + the change; not committed while 346341,
  346442, 346584 run):
  - `experiments/_common.py`: `add_model_args(..., resolution=True)` adds `--res lo|hi`; `load_model(..., res=)`
    applies `core.backbones.base.set_resolution` (refuses `--res` with `--max-pixels`). `evaluate.py` untouched.
  - `experiments/probe_attention.py`, `experiments/probe_hahn.py`: take `--res` and pass it on.
  - `experiments/probe_hahn.py`: `NullEdit(AssertionError)` for a member whose edited frame equals the base frame;
    `run_sample` skips such a row on an ablation pair (counted as `null_edit`) and still stops on a rendered pair.
  - Tests: `tests/test_common.py` (flag, `load_model` with a resolution mode), `tests/test_flip_pairs.py`
    (the null-edit rule); both files pass from the draft on the login node. Goldens: the 11 probe `config.json`
    gain `"res": null` (nothing else changes; the suite on the node is the proof).
  - Cell files: `s0_res.txt`, `m2_internvl_reslo.txt` (-> `m2/photo_reslo/vnbench/`), `m4_internvl_reslo.txt`
    (-> `m4/hahn/internvl3.5-8b_reslo/`). New output roots, so no fit mixes tiled and one-tile runs.
- **S0 (`--res`), job 346912** `s0_res` (a100-public, 2h_2g, 01:45:00; REPO_ROOT = the draft): InternVL `--res lo`
  at N = 8, photograph plain + gated (1 row per task) and the flip probe (1 pair per task); side task = the
  draft's full CPU suite. Run dirs `outputs/_scratch/mechanism_s0/res/`. Dry-run read. Green = about 260 tokens
  per frame, gated filler mass 0, a pair on every task, `TESTS PASSED 24/24`.

### 2026-12-09 17:10 S0 (`--res`) — GREEN (job 346912, n309, 00:24:17); the status command
- CHAIN PASSED 3/3 from the draft tree. InternVL at `--res lo` (`[model] resolution mode lo: {'crop_to_patches':
  False}`, recorded in every config.json): 265–269 tokens per frame at N = 8 (2,118–2,137 tokens per prompt; the
  tiled runs had 6 K–27 K). Gated photograph: filler mass 0.0 on 9 of 9 rows. Flip probe: 1 pair on each of the 9
  tasks, plain + gated. Run dirs `outputs/_scratch/mechanism_s0/res/{m2_vnbench_plain,m2_vnbench_gated,m4_internvl}/`.
- Side task: the draft's full CPU suite, `TESTS PASSED 24/24  FAILED: none` (the 11 probe goldens with
  `"res": null` in config.json; no other golden changed).
- The commit and the three reruns wait for 346341, 346442 and 346584 to end.
- 346442 `c1_mmred_seq64` will hit its 04:00:00 wall at 18:03 inside its last read (G_seed2; a read takes about
  59 min, the wall leaves 44): my time estimate was short. A walltime extension is not permitted to users. The
  resubmit runs that one read again (done markers skip the other ten).
- For Tal (asked how to follow the jobs): `bash sbatch/mechanism/status.sh [job id]` prints, per job in the queue,
  the wrapper, the cell file, the step and its python command, the log to tail and the newest run dir, read live
  from squeue and the log (`db6095f`, `613cf2c`); `chain.sbatch` now prints its cell file in the log's first line.
  From here on every submission is announced with job id, cell file, script, log and output folder.

### 2026-12-09 18:08 c1_mmred_seq64 timed out in its last read, as predicted; resubmitted (347187)
- 346442: TIMEOUT at 04:00:17 with 10 of 11 commands done; G_seed2 stopped at 512 of 1,200 rows (partial run dir
  `outputs/mechanism/c1/mmred_seq64/G_seed2/20261209_172642_faithful_twopass_kept-from`, not used).
- C1 MMReD seq 64 so far (1,200 rows): T 0.128, E 0.513, P 0.285, O 0.512, G_stored 0.447, G_seed0 0.451,
  G_seed1 0.439. Gated is about +0.16 above plain: in band so far; the paired interval comes with the table.
- **Resubmitted: job 347187** `c1_mmred_seq64` (a100/l40s, 24h_4g, 02:30:00, N=64): cell file
  `sbatch/mechanism/cells/c1_mmred.txt`, the one command left is `experiments/evaluate.py` (gated two-pass read
  with fold seed 2), log `logs/c1_mmred_seq64-347187.out`, run dir under `outputs/mechanism/c1/mmred_seq64/G_seed2/`.
- 346341 `b2_mmred` will hit its 06:00:00 wall at about 19:06 inside the seq 128 reads (about 85 min each, three
  of them, started 16:31); the rest is resubmitted after the probe commit.

### 2026-12-09 19:00 landed: B2 MMReD complete (in band), C2 MMReD seq 64 complete (in band); m3_N128 started on the H200
- **B2 MMReD, 346341 `b2_mmred`: CHAIN PASSED 20/20 (5:45:31). In band.** (My 18:08 forecast of a timeout was wrong:
  the k = 4 and k = 8 reads at seq 128 took 13 and 20 min, not 85.) SigLIP-base top-k selection read by the frozen
  7B, 1,200 rows per seq_len; table `outputs/mechanism/b2/SELECTION_mmred.md` (cells `cells_mmred.tsv`):

  | seq_len | k = evidence | k = 4 | k = 8 | plain P | gated G | G − best SigLIP (paired) |
  |---|---|---|---|---|---|---|
  | 8 | 0.507 | 0.528 | 0.515 | 0.515 | 0.560 (4 fits) | +0.031 [+0.002, +0.061] |
  | 16 | 0.427 | 0.431 | 0.444 | | | |
  | 32 | 0.336 | 0.361 | 0.359 | | | |
  | 64 | 0.317 | 0.300 | 0.308 | 0.285 | 0.446 (3 fits so far) | +0.129 [+0.103, +0.154] |
  | 128 | 0.239 | 0.267 | 0.252 | | | |

  - At seq 64 SigLIP's selection is 13–15 points below the gate and at most 3 points above plain (only
    k = evidence has an interval above 0: +0.032 [+0.004, +0.058]).
  - At seq 8 every SigLIP row is below the gate with an interval that excludes 0 (+0.031 to +0.053), but the
    closest (k = 4) is 3.1 points below with a lower bound of 0.2: against the rule "within ~2 points of G" this
    is the nearest row of the cell. The gate's own gain over plain is 4.5 points there, so there is little room.
  - Sanity: at seq 8, k = 8 keeps every frame and equals the plain read on every row (difference 0 exactly).
- **C2 MMReD seq 64, 346584 `c2_mmred_seq64`: CHAIN PASSED 3/3 (3:40). In band.** Table
  `outputs/mechanism/c2/POSITIONS_mmred_seq64.md` (1,200 rows, the oracle's kept sets): far question 0.535,
  spread 0.521, original positions 0.522; packed oracle O 0.512, plain P 0.285. far − P +0.250 [+0.222, +0.278]
  against O − P +0.228 [+0.200, +0.255]: moving the question far away does not reproduce any of the plain loss
  (far − O +0.022 [+0.006, +0.040]); neither do the original positions (original − O +0.009 [−0.010, +0.028]).
- 346253 `m3_N128` started on the H200 at 18:37 (one command, `experiments/probe_hahn.py`, 14:00:00).

### 2026-12-09 20:00 C1 complete (in band); probe changes committed (`80fd6cb`); the three reruns submitted
- **C1 MMReD seq 64, 347187: CHAIN PASSED 11/11 (1:36:26); G_seed2 0.452. C1 is complete, all four cells in
  band** (the G − P interval excludes 0 everywhere). Table `outputs/mechanism/c1/DECOMPOSITION.md` (cells
  `cells.tsv`; G = the stored gate + 3 fold seeds, paired bootstrap over rows):

  | cell | T | E | P | O | G (min–max of 4 fits) | G − P | G − O |
  |---|---|---|---|---|---|---|---|
  | VNBench N=64 | 0.250 | 0.880 | 0.717 | 0.879 | 0.868 (0.868–0.869) | +0.151 [+0.130, +0.173] | −0.011 |
  | VNBench N=128 | 0.250 | 0.880 | 0.688 | 0.891 | 0.880 (0.879–0.881) | +0.192 [+0.168, +0.217] | −0.011 [−0.016, −0.005] |
  | MMReD seq 8 | 0.189 | 0.640 | 0.515 | 0.634 | 0.560 (0.552–0.564) | +0.045 [+0.016, +0.072] | −0.074 [−0.092, −0.058] |
  | MMReD seq 64 | 0.128 | 0.513 | 0.285 | 0.512 | 0.447 (0.439–0.452) | +0.162 [+0.136, +0.189] | −0.065 [−0.082, −0.049] |

- 346253 `m3_N128` was PREEMPTED on the H200 at 19:41 after 1:04 (no pair measured: it never got past start-up)
  and is pending again. With 347187 done, no chain was running: **the probe changes were committed then
  (`80fd6cb`)**, by the rule as recorded. R12 stays a draft (346281 `r12_tests` still pending on cpu-amd).
- **Reruns submitted 19:55** (dry-runs read; a100 / l40s; preflight: 12h_4g 3 free, 24h_1g 4 free; all pending
  on Priority at submit):

  | job | cell file | script | wall | log | results under |
  |---|---|---|---|---|---|
  | 347347 `m2_internvl_reslo` | `sbatch/mechanism/cells/m2_internvl_reslo.txt` (7 commands) | `experiments/probe_attention.py --res lo` | 12h_4g, 04:00 | `logs/m2_internvl_reslo-347347.out` | `outputs/mechanism/m2/photo_reslo/vnbench/planted_N<N>/<arm>/` |
  | 347348 `m4_internvl_reslo` | `sbatch/mechanism/cells/m4_internvl_reslo.txt` (5 commands) | `experiments/probe_hahn.py --res lo` | 12h_4g, 10:00 | `logs/m4_internvl_reslo-347348.out` | `outputs/mechanism/m4/hahn/internvl3.5-8b_reslo/planted_N<N>/` |
  | 347349 `m4_qwen` | `sbatch/mechanism/cells/m4_qwen.txt` (N = 64 only; four done markers) | `experiments/probe_hahn.py` | 24h_1g, 02:30 | `logs/m4_qwen-347349.out` | `outputs/mechanism/m4/hahn/qwen2.5-vl-7b/planted_N64/` |

### 2026-12-09 22:30 landed: M4 Qwen complete (in band); M2 VNBench at one tile (**preference far from the 7B's: stop and report**)
- **347349 `m4_qwen`: CHAIN PASSED 5/5 (1:39:41, n309); four commands skipped by their done markers, N = 64 ran
  (5,479 s).** Run dir `outputs/mechanism/m4/hahn/qwen2.5-vl-7b/planted_N64/20261209_203208_347349`; 180 pairs,
  two control rows skipped as null edits (`video9812_cnt_insert1`, `v_nciIPwJTok8_cnt_edit1`). The verify script
  printed MISSING for `--n-frames 64` because it reads the first command line of the log (N = 8, skipped); the
  executed command line of step 4 holds `--n-frames 64` (read in the log).
  - **M4 Qwen, N = 8..128: in band.** Table `outputs/mechanism/m4/ALPHA_qwen.md` (fit `alpha_qwen_N8-128.*`;
    the partial `planted_N64/20261209_132938_346251` left out). L20, final position: plain alpha
    ret 0.02 / 0.05 / 0.14, ord 0.23 / 0.19 / 0.14, cnt 0.22 / 0.22 / 0.31 (every interval above 0; the weakest
    is ret_edit1 [0.00, 0.03]); gated between -0.01 and +0.07 on 9 of 9 (largest: cnt_insert1 +0.07 [-0.12, +0.18]).
- **347347 `m2_internvl_reslo`: CHAIN PASSED 7/7 (1:48:32, n309).** Seven run dirs under
  `outputs/mechanism/m2/photo_reslo/vnbench/planted_N<N>/<arm>/2*_347347`; `[model] resolution mode lo` on all
  seven, 180 rows each, no skips; 259 tokens per frame (median prompt 33,220 tokens at N = 128).
  - **M2 VNBench x InternVL at one tile: lands in "preference far from the 7B's".** Tables
    `outputs/mechanism/m2/SHARE_LAW_vnbench_reslo.md` and `outputs/mechanism/m2/PREFERENCE_vnbench.md`.
    - First half of the band holds: the needle share of the frame mass falls with N and follows the law
      (module 21: 0.366 / 0.207 / 0.106 / 0.060 / 0.024 measured against 0.366 / 0.197 / 0.100 / 0.050 / 0.024);
      gated: filler mass 0.0 on every (row, layer, head), needle share the same at N = 16 and N = 64.
    - Second half fails: fitted e^s 1.21 / 1.09 / 1.07 / 1.06 / 0.98 at modules 15 / 21 / 26 / 31 / 35; the 7B on
      the same rows has 1.02 / 1.50 / 1.94 / 2.85 / 3.18 at layers 12 / 16 / 20 / 24 / 27. The tiled run had shown
      the same (0.96-1.06), so tiling was not the cause.
    - Per N (pooled mass per needle frame over per filler frame): InternVL module 15 rises 1.09 -> 2.73 from
      N = 8 to 128, the same as the 7B's layer 12 (1.07 -> 2.61); modules 21-31 stay at 1.0-1.6 where the 7B's
      layers 16-27 rise to 4.4-12.0. Retrieval tasks keep some preference at module 21 (1.4 -> 2.1); counting and
      ordering are at or below 1 at modules 26 / 31 for N = 128 (0.62-0.84).
    - The photograph is a valid reading: first-token accuracy 0.817 / 0.800 / 0.761 / 0.722 / 0.667 at
      N = 8..128, in line with the stored letters readout.
    - Limits: five of 36 modules were photographed (the 7B's five layers scaled by 36 / 28); a peak between
      them is not excluded. On MMReD the same model has e^s 2.4-2.5 at modules 21 / 26.
  - By the brief's rule the campaign **stops here for Tal's word**; no new submission. Jobs already in the queue
    keep running: 347348 `m4_internvl_reslo` (step 4 of 5 at 22:10), 344086-88 (B1), 346253 `m3_N128` and
    346281 `r12_tests` (both pending).

### 2026-12-10 00:05 landed: M4 InternVL at one tile (in band); M4 complete
- **347348 `m4_internvl_reslo`: CHAIN PASSED 5/5 (3:37:48, n307).** Run dirs
  `outputs/mechanism/m4/hahn/internvl3.5-8b_reslo/planted_N{8,16,32,64,128}/2*_347348`; `resolution mode lo` on all
  five, 180 pairs each, too_long 0; at N = 64 the same two control rows as on Qwen skipped as null edits.
  Plain at N = 8..128, gated at N = 8..64 (as the cell file says).
- **M4 InternVL: in band (influence decays with N on plain, flat under the gate).** Table
  `outputs/mechanism/m4/ALPHA_internvl_reslo.md` (fit `alpha_internvl_reslo_N8-128.*`). Final position:
  - module 21: plain alpha ret 0.05 / 0.10 / 0.17, ord 0.09 / 0.19 / 0.10, cnt 0.10 / 0.18 / 0.22; positive on
    9 of 9, interval above 0 on 8 of 9 (cnt_edit1 [-0.03, +0.23]). Gated between -0.01 and +0.08, every interval
    includes 0, medians equal to the first decimal over N = 8..64 on 7 of 9 tasks.
  - module 26: plain 0.07-0.22, interval above 0 on 7 of 9 (cnt_edit1 and cnt_insert1 include 0); gated flat.
  - module 36 (the last): weaker, plain -0.00 to +0.18, interval above 0 on 3 of 9; ret_edit1 flat (397 -> 397).
    Qwen's last layer (28) keeps the decay on 8 of 9.
  - Read with M2: on InternVL the attention photograph shows no needle preference on VNBench, and the causal
    probe still shows the decay with N and its removal by the gate.
- The campaign stays stopped on M2 (reported 22:30, no answer yet). In the queue: 344086-88 (B1), 346253
  `m3_N128`, 346281 `r12_tests` (both pending).

### 2026-12-10 04:00 B1 training finished on all three seeds; evaluation not submitted (campaign stopped on M2)
- **344086 / 344087 / 344088 `b1_train_s{0,1,2}`: COMPLETED** (1-04:53:46 on n322, 1-05:10:16 and 1-05:05:27 on
  n321). Run dirs `outputs/mechanism/b1_lora/train/seed{0,1,2}/20261208_21*_paper_nofence_none/` (4,800 train rows
  of seq 8 + 16, 200 val rows, 3 epochs).

  | seed | val epoch 1 | val epoch 2 | val epoch 3 | train loss (3 epochs) | adapter on disk |
  |---|---|---|---|---|---|
  | 0 | 0.645 | 0.630 | 0.640 | 0.091 / 0.063 / 0.054 | epoch 1 (the best; later epochs did not overwrite it) |
  | 1 | 0.570 | 0.675 | 0.690 | 0.089 / 0.067 / 0.055 | epoch 3 |
  | 2 | 0.635 | 0.630 | 0.675 | 0.091 / 0.068 / 0.056 | epoch 3 |
  | mean | 0.617 | 0.645 | 0.668 | | |

- **The undertraining rule (recorded 2026-12-08: val still rising at epoch 3 => `inconclusive (undertrained)`)
  is close to firing.** Two of three seeds have their best epoch last and the mean rises by 0.023 in the last
  epoch; one val accuracy on 200 rows has a standard error of about 0.033, so no single last-epoch gain
  (+0.010 / +0.015 / +0.045) is outside noise. The verdict is left open until the test evaluation; it is flagged
  to Tal with the option of two more epochs.
- **Not submitted:** the full evaluation (`sbatch/mechanism/b1_eval.sbatch`, test seq 8..128, 1,200 rows per split
  and seed). The campaign is stopped for Tal's word on M2; this is the first job to go when it resumes.
- Also landed: 346281 `r12_tests` green on the R12 draft (restructure STATE). In the queue: 346253 `m3_N128` only
  (pending on the H200 since its preemption at 19:41).

### 2026-12-10 11:30 Tal's word: M2 reworded; B1 gets longer training; campaign resumes
- **Tal (11:15): "yes to both, reword m2 and run the b1 with more epochs i want it to definitivly nor be
  undertrained".**
- **M2, accepted claim:** the share law's FORM holds on both backbones (the evidence share of the frame mass falls
  as k e^s / (k e^s + N - k); under the gate the filler mass is 0 and the share does not move with N). The
  preference constant e^s is specific to backbone and dataset (Qwen 1.94 on VNBench and 1.79 on MMReD
  char_at_frame; InternVL 2.4-2.5 on MMReD and 0.98-1.21 on VNBench at the five photographed modules). "e^s near
  the 7B's" is dropped. The causal half (M4) holds on InternVL.
- **M2 follow-up, job 349471 `m2_internvl_layers`** (cell file `sbatch/mechanism/cells/m2_internvl_layers.txt`,
  5 commands: `experiments/probe_attention.py --res lo --arm plain --layers 0..35`, N = 8..128, the same 180
  rows): `-p a100-public --qos=12h_4g --time=04:00:00 --mem=72G`; log `logs/m2_internvl_layers-349471.out`;
  results `outputs/mechanism/m2/photo_reslo_layers/vnbench/planted_N<N>/plain/`. Reading: the largest e^s over
  the 36 modules against the 7B's largest (3.18 at layer 27). Its SIDE task is the CPU suite of the rebuilt R12
  draft (restructure STATE).
- **B1, longer training (so the cell cannot be called undertrained).** The legacy trainer has no resume flag and
  `legacy/` is read-only, so "more epochs" is three fresh runs: the same recipe and the same 4,800 train rows
  (2,400 per config, seeds 0 / 1 / 2, constant lr 2e-4), **8 epochs** instead of 3 and **600 val rows** instead of
  200 (standard error of one val reading 0.020 instead of 0.033). No early stop: the whole 8-point val curve is
  the evidence. One epoch is 9.5 h, so 8 epochs are about 78 h inside the 4-day wall (9 would leave 8 h of margin).
  h200-shared is left out of the partition list (346253 was preempted there twice; a requeued trainer restarts
  from zero).

  | job | wrapper | python script | wall | log | results under |
  |---|---|---|---|---|---|
  | 349458 `b1_ep8_s0` | `sbatch/mechanism/b1_train.sbatch` (`SEED=0 LIMIT=2400 EPOCHS=8 VAL_LIMIT=600`) | `legacy/v2/experiments/train.py --no-fence --layout paper` | 4d_1g, 4-00:00:00 | `logs/b1_ep8_s0-349458.out` | `outputs/mechanism/b1_lora/train_ep8/seed0/` |
  | 349459 `b1_ep8_s1` | same, `SEED=1` | same | same | `logs/b1_ep8_s1-349459.out` | `.../train_ep8/seed1/` |
  | 349460 `b1_ep8_s2` | same, `SEED=2` | same | same | `logs/b1_ep8_s2-349460.out` | `.../train_ep8/seed2/` |

  Verdict rule for the 8-epoch runs (stated now): "not undertrained" = on every seed the best val epoch is not the
  last one, or the last two epochs gain less than 0.02 (one standard error) over the best earlier epoch; else the
  cell stays `inconclusive (undertrained)` and the next step is the full train set on the 7-day QOS (Tal's OK
  needed for `contrib`).
- **B1, evaluation of the finished 3-epoch runs** (the adapters on disk: seed 0 = its epoch 1, seeds 1 / 2 =
  epoch 3; test seq 8..128, all 1,200 rows per split): gives the test ladder at 3 epochs, to set next to the
  8-epoch ladder.

  | job | wrapper | python script | wall | log | results under |
  |---|---|---|---|---|---|
  | 349467 / 349468 / 349469 `b1_ev3_s{0,1,2}` | `sbatch/mechanism/b1_eval.sbatch` (`NLIST="8 16 32 64"`) | `legacy/v2/experiments/evaluate.py --adapter ... --arm plain` | 24h_4g, 16:00:00 | `logs/b1_ev3_s<seed>-<job>.out` | `outputs/mechanism/b1_lora/eval_3ep/seed<seed>/seq_len_<N>_test/` |
  | 349462 / 349464 / 349466 `b1_ev3_s{0,1,2}_N128` | same (`NLIST=128`) | same | 24h_1g, 14:00:00 | `logs/b1_ev3_s<seed>_N128-<job>.out` | `.../eval_3ep/seed<seed>/seq_len_128_test/` |

  - Preflight before the batch: every GPU busy; free slots 12h_4g 3, 24h_1g 4, 24h_4g 3, 4d_1g 7. Dry-runs read.
    Command lines verified on the four that started (349458, 349462, 349464, 349466): PASS.
  - **My error:** I first put the three 8..64 jobs on 12h_4g (349461 / 349463 / 349465, 12:00:00), then saw that
    on a slow node the four splits take about 10 h, and cancelled them to resubmit with 16 h. Two had started
    six seconds before the cancel, so their GPUs were given back and the replacements are pending. Nothing was
    read; a stray `eval_3ep/seed1/seq_len_8_test/runner-349463.log` is left (no run dir).
  - Cluster change: `scontrol update ... QOS=` on a pending job is now refused ("changes require a new
    submission"); only time / name / comment can be updated. The skill note is out of date (R15).
- In the queue as well: 346253 `m3_N128` (pending on the H200).

### 2026-12-10 11:40 M3 at seq 128: the two mask-free arms submitted on an A100 (the H200 fallback)
- 346253 `m3_N128` has been pending on the H200 since its second preemption (2026-12-09 19:41). As planned on
  2026-12-09, the arms that need no mask no longer wait for it: **job 349480 `m3_N128_unfenced`**, cell file
  `sbatch/mechanism/cells/m3_N128_unfenced.txt` (one command: `experiments/probe_hahn.py --arms plain qfirst
  --config seq_len_128`, the same five types, 30 pairs, 12 with floors), `-p a100-public,l40s-public,l40s-shared
  --qos=12h_4g --time=12:00:00 --mem=64G`; log `logs/m3_N128_unfenced-349480.out`; results
  `outputs/mechanism/m3/hahn/seq_len_128_unfenced/`. Estimate 5-8 h (seq 64 with three arms took 3:03 on an A100).
- 346253 stays in the queue for the gated arm; if it lands, its three-arm run replaces this one in the fit.
- Preflight 11:34: no free GPU on any partition (300+ jobs pending on a100 / l40s / rtx6k each); 10 of my jobs
  running; free QOS slots 12h_4g 2, 24h_1g 1, 4d_1g 4, 72h_8g 1.
- This chain job reads the working tree, so the R12 commit now also waits for it.

### 2026-12-10 12:30 landed: M2 all-module photograph (no hidden peak; the reworded claim stands)
- **349471 `m2_internvl_layers`: CHAIN PASSED 5/5 (0:53:38, n307)**; command line verified (PASS). Run dirs
  `outputs/mechanism/m2/photo_reslo_layers/vnbench/planted_N{8,16,32,64,128}/plain/2*_349471`, 180 rows each.
- **Result:** table `outputs/mechanism/m2/PREFERENCE_vnbench_all_modules.md`. The largest fitted e^s over the 36
  modules is **1.33 (module 13)**; the 7B has 1.94 at layer 20 and 3.18 at layer 27. Modules 15 / 21 / 26 / 31 / 35
  reproduce the five-module run exactly (1.21 / 1.09 / 1.07 / 1.06 / 0.98).
  - Modules 9-16: e^s 1.02-1.33 and a per-frame ratio that grows with N (module 9: 1.12 at N = 8 to 4.14 at
    N = 128), on 2-14 % of the answer row's attention.
  - Modules 17-34, where the frames take 28-60 % of the attention: e^s 1.06-1.13 at every module.
  - So the five-module photograph did not miss a preference between its modules. M2's reworded claim stands as
    accepted; the limit "5 of 36 modules" is closed.
- The job's SIDE task (the CPU suite of the rebuilt R12 draft): `TESTS PASSED 24/24  FAILED: none` (restructure STATE).
- Running: 349458-60 (B1, 8 epochs), 349462 / 64 / 66 and 349467-69 (B1 evaluation of the 3-epoch adapters),
  349480 `m3_N128_unfenced` (started 11:36 on n322). Pending: 346253 `m3_N128` (H200).

### 2026-12-10 15:15 landed: M3 at seq 128 (plain, qfirst); B1 trainers preempted and resubmitted; R12 committed
- **349480 `m3_N128_unfenced`: CHAIN PASSED 1/1 (3:25:58, n322)**; command line verified (PASS); run dir
  `outputs/mechanism/m3/hahn/seq_len_128_unfenced/20261210_113728_349480`; render canary 15,616 / 15,616 frames
  pixel-identical; replay floor 0. Pairs: 30 per type, except rooms_visited 2 (48 of 50 rows admit no flip at 128
  steps: nearly every row already visits all six rooms).
- **M3 with N = 128** (table `outputs/mechanism/m3/ALPHA_N8-128.md`, fit `alpha_N8-128.{json,csv,log}`; the
  N = 8..64 table stays as `ALPHA_N8-64.md`). L20, answer position; plain and qfirst over N = 8..128, gated over
  N = 8..64 (gated N = 128 still waits for 346253 on the H200):

  | type | plain alpha | qfirst alpha | gated alpha (N <= 64) |
  |---|---|---|---|
  | char_at_frame (needle) | 0.60 [0.44, 0.70] | 0.82 [0.70, 1.01] | 0.02 [-0.05, 0.07] |
  | steps_in_room | 0.99 [0.82, 1.05] | 0.92 [0.86, 0.97] | 0.79 [0.57, 1.31] |
  | crowd_count | 0.68 [0.53, 0.74] | 0.71 [0.59, 0.86] | 0.63 [0.51, 0.79] |
  | rooms_visited (2 pairs at N = 128) | 0.42 [0.22, 0.87] | 0.71 [0.48, 0.88] | 0.58 [0.52, 0.67] |
  | first_at_room | 0.45 [0.26, 0.56] | 0.34 [0.26, 0.44] | 0.65 [0.56, 0.84] |

  - Against the reworded claim (accepted 2026-12-09): **holds through N = 128.** Influence falls with N on every
    type on both mask-free arms, every interval above 0. No new "changes the claim" landing.
  - The needle steepens at its last point (plain median 7.5 at N = 64, 3.6 at N = 128): its plain alpha moves from
    0.46 (N <= 64, the anchor range) to 0.60. The slope per doubling is not constant (0.45, 0.27, 0.73, 1.06), so
    a single exponent is a summary of the curve, not a law.
  - Count regression with N = 128 added (same script): steps_in_room plain exponent in N 0.73 [0.59, 0.87], in the
    count 0.07 [-0.06, 0.19]; crowd_count plain 0.37 [0.23, 0.51] and 0.19 [0.05, 0.33]. Same picture as at
    N <= 64: on plain the decay is in N.
  - **Caveat, new, for the paper's wording** (table "flip against control" in the same file; 12 control pairs per
    type and N): on plain the needle's flip moves the answer state 3-5 times as much as an answer-keeping control
    edit from N = 16 on; on steps_in_room and crowd_count the ratio is 1.0-1.6 at every N, N = 8 included (qfirst
    the same). On the counting types most of the measured influence, and most of its decay, is the response to any
    one-frame edit, not to the edit that changes the answer. Under the gate a control edit in a hidden frame has
    influence 0, so the gated column is answer-relevant. This does not contradict the reworded claim; it limits
    what "influence" may be called on the counting types on plain. Reported to Tal.
- **B1, incident: two of the three 8-epoch trainers were preempted three times in four hours.** 349458 (seed 0)
  and 349459 (seed 1) ran on n321; that node also belongs to the partition `l40s-benisty`, whose jobs run on the
  `contrib` QOS, and `contrib` preempts every regular QOS (`PreemptType=preempt/qos`). Each requeue restarted the
  trainer from zero (the legacy trainer has no resume). 349460 (seed 2) is on n322, which has no owner partition,
  and has not been touched (3:46 at 15:11). The evaluation job 349468 was preempted three times as well and now
  runs on n308.
  - `scontrol update ... Partition=` is refused like the QOS change, so both were cancelled while pending (no
    progress to lose) and resubmitted with the same arguments on nodes without an owner partition:

    | job | wrapper (knobs) | runs | partition, QOS, wall | log | results |
    |---|---|---|---|---|---|
    | 350146 `b1_ep8_s0` | `sbatch/mechanism/b1_train.sbatch` (`SEED=0 LIMIT=2400 EPOCHS=8 VAL_LIMIT=600`) | `legacy/v2/experiments/train.py --no-fence --layout paper` | `-p l40s-public,a100-public`, 4d_1g, 4-00:00:00 | `logs/b1_ep8_s0-350146.out` | `outputs/mechanism/b1_lora/train_ep8/seed0/` |
    | 350147 `b1_ep8_s1` | the same, `SEED=1` | the same | the same | `logs/b1_ep8_s1-350147.out` | `outputs/mechanism/b1_lora/train_ep8/seed1/` |

    Dry-run command lines equal 349460's (seed aside). Both started within minutes: 350146 on n313, 350147 on n306
    (A100 40 GB; the trainer holds 27.4 GB on the L40S).
  - Dead run dirs of the preempted attempts (no adapter, left in place): `train_ep8/seed0/20261210_{112327,
    133607,143722}_*`, `train_ep8/seed1/20261210_{112701,133630,143750}_*`.
  - Rule from now on: a job longer than about an hour without a resume goes to `l40s-public` (n322) or
    `a100-public` only. Nodes with an owner partition, where `contrib` jobs preempt: n321 (l40s-benisty), n315
    (h200-dds), n317-318 (rtx6k-shocher), n319-320 (b200-sharir). 349464 `b1_ev3_s1_N128` is still on n321
    (24h_1g); if it is preempted it is resubmitted on the safe nodes.
  - Cost: seeds 0 and 1 lose four hours; their 8 epochs now end around 2026-12-13 21:00.
- **R12 committed (`4cce6ef`)** in the quiet window after 349480 (no chain job running; restructure STATE).
- Queue 15:11: running 349460, 350146, 350147 (trainers), 349462 / 64 / 66 and 349467-69 (evaluation of the
  3-epoch adapters); pending 346253 `m3_N128` (H200).

### 2026-12-10 16:15 the two analysis leftovers (M1 per-frame mass, B3 against the 7B); INDEX filled; Part A complete
- **M1 leftover, rooms_visited (k = N):** table `outputs/mechanism/m1/PER_FRAME_rooms_visited.md` (from the plain
  `block_mass.csv` of job 346246, 20 rows per N). The mass all frames receive together is nearly constant in N (L20:
  0.265 / 0.291 / 0.295 / 0.308 / 0.337 at N = 8..128), so one frame's mass falls almost as 1/N: 0.0331 -> 0.0026,
  slope -0.92 at L20 (-0.85 to -0.94 over L12..L27). In band with M1 (the k = N end of the share law). Scratch
  script `m1_per_frame.py` (session scratchpad; the method is described in the table file).
- **B3 leftover, VNBench, the 7B on the 32B's rows:** table `outputs/mechanism/b3/SCALE_vnbench_vs_7B.md`. On the
  same 450 rows per N the 7B reads 0.836 / 0.804 / 0.769 / 0.733 / 0.660 and the 32B 0.864 / 0.853 / 0.813 / 0.811 /
  0.758; the paired lead of the 32B grows from +0.029 [-0.002, +0.060] at N = 8 to +0.098 [+0.060, +0.136] at
  N = 128. B3 stays in band (the 32B falls with N); the wording should say that scale removes part of the drop
  (about 40 % on these rows), not none of it. Script (run from the repo root; numpy only):

  ```python
  import csv, glob
  from pathlib import Path
  import numpy as np

  def newest(cell):
      runs = sorted(p for p in glob.glob(f"{cell}/2*") if Path(p, "eval.csv").is_file())
      return runs[-1] if runs else None

  def correct(run):
      return {r["qid"]: int(r["correct"]) for r in csv.DictReader(open(f"{run}/eval.csv"))}

  rng = np.random.RandomState(0)
  for n in (8, 16, 32, 64, 128):
      a = correct(newest(f"outputs/mechanism/b3/vnbench/planted_N{n}"))
      b = correct(newest(f"outputs/scaleup/vnbench/qwen2.5-vl-7b/s1_eval/native_mp151200/planted_N{n}/plain"))
      shared = sorted(set(a) & set(b))
      x, y = np.array([a[q] for q in shared], float), np.array([b[q] for q in shared], float)
      idx = rng.randint(0, len(shared), size=(10000, len(shared)))
      low, high = np.percentile((x[idx] - y[idx]).mean(axis=1), [2.5, 97.5])
      print(n, len(shared), x.mean(), y.mean(), x.mean() - y.mean(), low, high)
  ```
- `outputs/mechanism/INDEX.md` now has one row per cell (runs, tables, headline).
- **Part A is complete:** R12 `4cce6ef`, R13 `fa6bc12`, R14 `f991ecb` green; R15 (docs) is commit `dca2d6f`, waiting
  for Tal's review (restructure STATE). CPU suite confirmations 350219 / 350238 pending on cpu-amd.
- What Part B still waits for: the six evaluations of the 3-epoch B1 adapters (running), the three 8-epoch trainers
  (349460, 350146, 350147; about 2026-12-13 21:00) and their evaluation, and 346253 (M3 gated N = 128, H200).
  Then the closing summary.

### 2026-12-10 17:45 — scheduler outage, waiters rebuilt; first 3-epoch evaluation landed
- **Incident (no job lost).** The SLURM controller did not answer between about 17:33 and 17:37
  (`Unable to contact slurm controller`; `sacct`: `Unable to connect to database`). My waiters tested
  `[ -z "$(squeue -h -j <ids> 2>/dev/null)" ]`, which is also true when the query fails, so three of them reported
  running or pending jobs as finished (350219 R13 suite, 346253 / 346254, the six evaluations). Nothing was recorded
  from those reports. Queue after the outage: 349460, 350146, 350147 (trainers) and 349464, 349466, 349467, 349468,
  349469 (evaluations) RUNNING with their elapsed times intact; 346253, 350219, 350238 still PENDING.
- **Fix.** New waiter helper (scratchpad `wait_jobs.sh`): a job set counts as finished only when the queue query
  exits 0 and lists none of the ids on two reads in a row. All waiters restarted on it; the three old ones that
  were still alive were stopped.
- **349462 `b1_ev3_s0_N128` COMPLETED** (6:05:15, n312; real, in `sacct`): 3-epoch adapter, seed 0, seq 128 test:
  513/1200 = 0.427 [0.402, 0.458]; numeric answers <= 16: 0.316 (n = 272), > 16: 0.000 (n = 78). Run dir
  `outputs/mechanism/b1_lora/eval_3ep/seed0/seq_len_128_test/20261210_112348_faithful`. 3-epoch ladder only: no B1
  verdict from it.

### 2026-12-11 01:45 — 3-epoch evaluations (5 of 6 landed); a correction: public nodes are not preemption-free
- **Correction of my 2026-12-10 15:15 statement.** I wrote that n322 and the a100 nodes cannot be preempted. The
  accounting records say otherwise. Evaluation **349468** (`b1_ev3_s1`, 24h_4g) was PREEMPTED on n308
  (`a100-public`) at 21:18 after 6:32 h and restarted on n322 at 21:26 (its fourth start). Cluster-wide,
  `sacct -a -X -D --state=PREEMPTED -S 2026-12-01`: 369 preemptions, of which 21 in `a100-public` (n306-313) and 3
  for `l40s-shared` jobs on n322 (one, another user's 4d_1g job, after 3.6 days). Per GPU job-hour: n321 one per
  14 h, a100-public one per 580 h, l40s-shared on n322 one per 460 h, l40s-public none in 218 h. No `contrib` job
  starts on those nodes at the time (the freed GPU goes to an ordinary job within seconds); I cannot see the cause
  from a user account.
- **What it means for the B1 trainers** (no resume): expected restarts per run about 0.12 (a100, 70 h) and 0.17
  (349460, `l40s-shared` on n322, 80 h): roughly a 1 in 3 chance that one of the three restarts from zero. A
  restart costs that seed about 3 days; the number freeze (about 2027-01-03) leaves room for it. No duplicate runs
  submitted. A watcher now reports as soon as a trainer shows `Restarts > 0` or leaves RUNNING.
  The skill's preemption text and the memory note are corrected.
- **Trainers, first epoch** (600 val rows): seed 2 (349460, L40S) val 0.698 after 35,813 s; seed 0 (350146, A100)
  0.700 after 30,986 s; seed 1 (350147, A100) 0.613 after 31,508 s. Eight epochs: about 69-70 h on the A100s (end
  about 2026-12-13 13:00) and 80 h on the L40S (end about 2026-12-13 19:00); all under the 96 h wall. The trainer
  saves the best adapter and appends `run.log` at every epoch, so a preempted run keeps its curve so far.
- **3-epoch adapters, test accuracy (1,200 rows per split; the 3-epoch ladder, no B1 verdict from it):**

  | seed | seq 8 | seq 16 | seq 32 | seq 64 | seq 128 | jobs |
  |---|---|---|---|---|---|---|
  | 0 | 0.772 | 0.711 | 0.604 | 0.511 | 0.427 | 349467, 349462 |
  | 1 | (rerunning) | (rerunning) | (rerunning) | (rerunning) | 0.397 | 349468 (running), 349464 |
  | 2 | 0.817 | 0.754 | 0.632 | 0.550 | 0.453 | 349469, 349466 |

  Seed 1's seq 8-64 values from the current start of 349468 so far: 0.807, 0.710, 0.582 (seq 64 running); they are
  entered when the job completes. All six jobs COMPLETED 0:0 except 349468.

### 2026-12-11 02:10 — **B1, 3-epoch ladder complete: the LoRA lift does not collapse at N >= 32 (REPORT TO TAL)**
- All six evaluations done (seed 1's seq 64 run finished at 21:18:57, two seconds before its job was recorded
  PREEMPTED; the requeued 349468 was only repeating finished splits, so I cancelled it at 02:05). Repeats of the
  same split on different nodes differ by 1-7 rows of 1,200.
- Table: `outputs/mechanism/b1_lora/LADDER_3ep_vs_frozen.md` (script next to it). All 24 types, 1,200 rows per N:

  | N | frozen plain P | gated two-pass G | oracle two-pass O | LoRA 3 epochs (seeds 0 / 1 / 2) | LoRA mean | LoRA - P | LoRA - G |
  |---|---|---|---|---|---|---|---|
  | 8 | 0.515 | 0.562 | 0.628 | 0.772 / 0.807 / 0.817 | 0.798 | +0.283 | +0.236 |
  | 16 | 0.415 | 0.547 | 0.597 | 0.711 / 0.710 / 0.754 | 0.725 | +0.310 | +0.177 |
  | 32 | 0.348 | 0.481 | 0.544 | 0.604 / 0.582 / 0.632 | 0.606 | +0.257 | +0.125 |
  | 64 | 0.285 | 0.447 | 0.512 | 0.511 / 0.492 / 0.550 | 0.518 | +0.233 | +0.071 |
  | 128 | 0.220 | 0.372 | 0.440 | 0.427 / 0.397 / 0.453 | 0.426 | +0.206 | +0.054 |

- **Reading against the band** ("LoRA lifts N <= 16 and collapses at N >= 32" | "LoRA holds at N >= 32 -> the paper
  needs a training-alternative section"):
  - What stays true: LoRA's accuracy still falls with N, by 0.37 from seq 8 to seq 128 (frozen plain: 0.30). It keeps
    53 % of its seq-8 accuracy (frozen plain 43 %, G 66 %). Fine-tuning on short sequences does not remove the
    dependence on N. Answers above 16 are never produced (1 of 312 over three seeds at N = 64 and 128).
  - What the band expected and does not happen: the lift over the frozen model does not vanish at N >= 32. It is
    +0.26 / +0.23 / +0.21 at seq 32 / 64 / 128, and plain LoRA is above the gated method at every N on the 24-type
    mean (all three seeds at seq 64 and 128) and level with the oracle two-pass from seq 64.
  - Per regime: on the seven fixed-k = 1 types LoRA falls 0.873 -> 0.569 while G stays 0.66 -> 0.63, so G passes
    LoRA from seq 64 (-0.03, -0.06); on the twelve growing-k types LoRA is above G at every N (+0.05 to +0.07 from
    seq 32); on the five whole-video types the gate cannot help (G = P) and LoRA is +0.18 to +0.41 above.
  - The epoch-1 preview (240 rows) had LoRA at 0.25 at seq 128, near the frozen 0.22: that is what "collapse"
    was read from on 2026-12-09. With 3 epochs and the full splits it is 0.43.
- **Status:** this is the 3-epoch ladder, and Tal's rule is that the verdict comes from the 8-epoch adapters. But
  more training is unlikely to make LoRA weaker, so I treat this as a likely landing in the "changes the claim if"
  column and report it now (campaign stop rule). Nothing else is submitted for B1 until Tal answers; the three
  8-epoch trainers keep running (Tal asked for them), and their evaluation is the next B1 step.

### 2026-12-11 11:00 — B1 3-epoch ladder split by question group (Tal asked why fine-tuning "suddenly works")
- Same runs as the 02:10 entry (three seeds, 1,200 rows per N; P / G / O from the stored frozen ladder). Groups:
  first / last appearance = final_app, first_app, first_at_room, last_at_room; growing counts = crowd_count,
  steps_in_room, rooms_visited; the other 17 types.

  | group | arm | seq 8 | 16 | 32 | 64 | 128 |
  |---|---|---|---|---|---|---|
  | first / last appearance (4) | P | 0.715 | 0.700 | 0.645 | 0.565 | 0.460 |
  | | G | 0.625 | 0.665 | 0.570 | 0.615 | 0.570 |
  | | O | 0.893 | 0.833 | 0.815 | 0.805 | 0.770 |
  | | LoRA | 0.978 | 0.947 | 0.905 | 0.907 | 0.868 |
  | growing counts (3) | P | 0.367 | 0.200 | 0.053 | 0.013 | 0.000 |
  | | G | 0.247 | 0.140 | 0.047 | 0.013 | 0.007 |
  | | O | 0.207 | 0.130 | 0.070 | 0.007 | 0.007 |
  | | LoRA | 0.598 | 0.420 | 0.296 | 0.069 | 0.000 |
  | the other 17 | P | 0.494 | 0.386 | 0.331 | 0.267 | 0.202 |
  | | G | 0.604 | 0.592 | 0.536 | 0.484 | 0.389 |
  | | O | 0.640 | 0.625 | 0.564 | 0.532 | 0.439 |
  | | LoRA | 0.791 | 0.727 | 0.590 | 0.505 | 0.397 |

- Reading: (1) on growing counts LoRA collapses to 0, as every earlier LoRA experiment (all on counting) showed;
  (2) on the other 17 types LoRA starts 0.19 above G at seq 8 and falls twice as fast (-0.39 against -0.22), equal
  to G at seq 128; (3) LoRA's whole lead over G at seq 128 on the 24-type mean (+0.054) comes from the four
  first / last types (0.868 against 0.570; G is weak on final_app 0.30 and last_at_room 0.32). Fine-tuning raises
  the level at the trained lengths and keeps (or steepens) the fall with N.
- Checked and rejected: answer priors. With one fixed answer per type (the most common gold at seq 16), LoRA at
  seq 128 scores 0.439 on the 888 rows where that answer is wrong and 0.389 on the 312 where it is right; the fixed
  answer alone scores 0.260 (0.362 if picked on the seq-128 split itself).
- This softens my 02:10 wording ("likely changes the claim"): the band's sentence "collapses at N >= 32" is true on
  counts only; elsewhere LoRA falls as fast as or faster than the frozen arms but from a higher start. Still for
  Tal to decide how the paper words it; formal verdict after the 8-epoch runs.

### 2026-12-11 11:10 — extension cells E1 (reader behind the gate) and E2 (selection rules): plan + S0 submitted
- **Tal, 2026-12-11** (after the B1 group table): try a larger frozen reader behind the gate (no fine-tuning),
  include a LoRA reference row, and run "the small fix" for `final_app`. These cells are not in the campaign brief;
  they are named E1 and E2 here.
- **What `core/mmred.py` says about the fix** (`evidence_frames`): in official MMReD every character is in a room
  at every step, so `first_app` / `final_app` evidence is frame 0 / frame N - 1, and the `*_at_frame` / `n_empty`
  types index frame t - 1. Seven types are purely positional: a per-frame probe under the fence cannot know N, and
  the right selector is an index rule read off the question, which equals the oracle label by construction (the
  stored O column already is its result: `final_app` 1.00). The new part is the **first / last rule on the eight
  trigger types** (`*_on_char_{first,final}_app`, `first_at_room`, `last_at_room`): the oracle keeps every trigger
  frame (k grows with N) and the read must find the first / last; keeping only that one frame makes it a k = 1
  read. That can exceed the stored O.
- **Kept-set files** (prototype builder `outputs/mechanism/e2_rules/build_rule_kept.py`, untracked; port to
  `experiments/select_frames.py` to be proposed if the cell matters): `outputs/mechanism/e2_rules/kept/<family>/
  seq_len_<N>.csv`, from the stored ladder's `kept` columns. O19 / G19 = oracle / fitted-gate sets on the 19 types
  where a gate can hide something (950 rows per N; the five whole-video types keep every frame and are not
  re-read); Or = oracle + first / last (400 rows per N); Gr = gate + index rule on the 7 positional types + first /
  last of the gate's kept set on the 8 trigger types (750 rows per N). At N = 128 the gate's first / last frame is
  the oracle's on 275 of 400 trigger rows (`first_at_room` 49/50, `last_at_room` 48/50, the six `*_on_char_*`
  types 24-34 of 50).
- **Planned readers:** 7B free generation on Or / Gr (E2; comparable with the stored ladder); 32B and 7B under
  `--readout constrained` on O19 / G19 / Or / Gr (E1); the three 3-epoch LoRA adapters (legacy v2 evaluator,
  `--adapter --two-pass --kept-from`) on the same four families. Rough cost after the smoke: about 30 GPU-hours.
- **S0 (2 rows per type, seq 64):** chain `sbatch/mechanism/cells/s0_e.txt` (32B constrained on O19 and Or; 7B
  constrained on O19; 7B free on O19 = anchor against the stored run, Or, Gr) and a LoRA read of O19 through
  `sbatch/mechanism/b1_eval.sbatch`. Dry-runs read. Green = every command exits 0, parse failures 0 under the
  constrained readout, `kept` written = `kept` given, the 7B free read reproduces the stored answers.

### 2026-12-11 11:45 — E1 / E2: S0 green, full runs submitted
- (Clock note: the headings of this file's 2026-12-11 entries "01:45", "02:10" and "11:00" run 25-45 minutes ahead
  of the commit times 01:23, 01:25 and 10:34; they are left as written because other files cite them.)
- **S0 green.** 351684 `s0_e` COMPLETED 0:0 in 12:01 (n307), CHAIN PASSED 6/6; 351685 `s0_e_lora` COMPLETED 0:0 in
  3:23. Seq 64, 2 rows per type. Every run read all its rows, wrote the `kept` it was given, 0 parse failures.
  The 7B free-generation re-read of the oracle sets gave the stored run's answer on 38/38 rows (anchor).

  | reader | O19 (38 rows) | Or (16 rows) | Gr (30 rows) |
  |---|---|---|---|
  | 7B free generation | 24/38 | 16/16 | 23/30 |
  | 7B constrained | 24/38 | | |
  | 32B constrained | 27/38 | 16/16 | |
  | LoRA seed 0 (3 epochs) | 30/38 | | |

  Smoke counts, not results. Run dirs `outputs/_scratch/mechanism_s0/e/`, `.../e_lora/seed0_O19/`.
- **Full runs** (dry-runs read; nothing under `core/`, `experiments/`, `sbatch/lib/` changed; new files: three cell
  files and `sbatch/mechanism/e1_lora_reread.sbatch`, which skips a (family, split) cell that holds a finished
  run, so a requeue goes on). All 1,200-row test splits staged; seq 8..128; kept files as in the 11:10 entry.
  - `cells/e1_q32b_oracle.txt`: 32B constrained on Or, O19 (10 runs) -> `e1_readers/q32b_constrained/`
  - `cells/e1_q32b_gate.txt`: 32B constrained on Gr, G19 (10 runs) -> same root
  - `cells/e_q7b.txt`: 7B free generation on Or, Gr (E2, 10 runs) -> `e2_rules/q7b_free/`; 7B constrained on the
    four families (20 runs) -> `e1_readers/q7b_constrained/`
  - `e1_lora_reread.sbatch` x seeds 0 / 1 / 2 (3-epoch adapters of 344086-88), four families x five lengths ->
    `e1_readers/lora_3ep/seed<s>/<family>/seq_len_<N>_test/`
  Chains and the LoRA wrapper both resume after a requeue, so the partition list includes `l40s-shared`.
  Expected: about 4.5 h per chain job and 5-7 h per LoRA job (S0 rates: 7B 25 K frames / h, 32B 11 K frames / h;
  94 K frames per reader).

### 2026-12-11 12:40 — M3 gated at N = 128 landed (346253): the reworded claim holds through N = 128
- **346253 `m3_N128`**: third start 2026-12-11 09:16 on n315, ran 2:45; the run finished (`report.txt`, `.chain_done`)
  and the job was then recorded PREEMPTED at 12:01:49, requeued, and COMPLETED in 18 s with nothing left to do
  (CHAIN PASSED 1/1). Run dir `outputs/mechanism/m3/hahn/seq_len_128/20261211_091654_346253` (plain, qfirst, gated
  on the same pairs; render canary 15,616/15,616 frames pixel-identical). Second time a job of ours is recorded
  PREEMPTED within seconds of its own end (349468 on n308 was the first): those two "preemptions" cost nothing.
- **Table `outputs/mechanism/m3/ALPHA_N8-128_gated.md`** (fit `alpha_N8-128_gated.{json,csv,log}`). L20, answer
  position, alpha over N = 8..128, plain / qfirst / gated:
  needle `char_at_frame` 0.62 [0.45, 0.69] / 0.85 [0.71, 1.00] / **0.02 [-0.02, 0.06]** (gated median influence
  27.6 / 27.1 / 27.4 / 26.3 / 25.8); `steps_in_room` 0.98 / 0.93 / 0.66; `crowd_count` 0.67 / 0.70 / 0.58;
  `rooms_visited` 0.42 / 0.74 / 0.33 (2 pairs at N = 128); `first_at_room` 0.47 / 0.36 / 0.49. Plain and qfirst
  agree with the mask-free run 349480 used on 2026-12-10 (needle 0.60 / 0.82 there).
- **Count regression with the gated arm through N = 128** (influence on log N and log count together): under the
  gate the exponent in N is -0.04 [-0.07, 0.00] (`steps_in_room`) and -0.07 [-0.18, +0.03] (`crowd_count`), and the
  exponent in the count is 0.66 [0.63, 0.70] and 0.71 [0.59, 0.84]. Plain: N exponent 0.74 and 0.35, count
  exponent 0.07 and 0.20. `rooms_visited` (every frame is evidence, the gate hides nothing) keeps an N exponent of
  0.54 under the gate.
- **Verdict M3: in band under the reworded claim, now through N = 128 on all three arms.** Influence falls with N
  on every type; behind the gate the dependence on N is gone and, on the two growing-count types, what remains is a
  decay in the count. The control caveat of 2026-12-10 stands (plain / qfirst counting flips are 1.0-1.6x an
  answer-keeping edit at every N; under the gate the control edit has no influence on four of five types).

## 2026-12-11 14:45 — E1 / E2 full runs: all six jobs started and their command lines verified

- Start times and nodes: 351698 `e1_q32b_orc` 13:35 n309 · 351699 `e1_q32b_gate` 14:14 n313 · 351700 `e_q7b` 14:26
  n321 · 351701 `e1_lora_s0` 14:38 n307 · 351702 `e1_lora_s1` 14:41 n307 · 351703 `e1_lora_s2` 14:41 n313. They
  waited two to three hours on reason `Priority` (public partitions full), not on a QOS cap.
- `verify_submit.sh` PASS on each (the backbone flag on the three chain jobs, the seed's adapter path on the three
  LoRA jobs, no DRY_RUN leak).
- 351700 landed on n321, an owner node where preemption is frequent. The chain runner skips commands that hold a
  `.chain_done` marker, so a requeue costs at most the command in flight; no action.
- Next: tables when the jobs end (waiter on the six ids; 32B jobs have a 9 h wall, LoRA jobs 12 h).

## 2026-12-11 23:25 — E1 / E2 landed (351698-351703): the first / last rule is the large effect; a larger frozen reader is a small one

- **Jobs.** 351698 (32B on oracle sets, 4:01 h, n309) and 351699 (32B on gate sets, 4:14 h, n313) COMPLETED, chain
  10/10 each. 351700 (7B, 30 commands) was preempted twice on n321 (owner node) and finished on n307, chain 30/30;
  one command was cut mid-run and left `e1_readers/q7b_constrained/G19/seq_len_16/20261211_153439_*` without
  `report.txt` (698 rows), its rerun `20261211_154935_*` is complete. 351701-03 (LoRA seeds 0-2) COMPLETED, 20/20
  cells each. 110 finished runs in all; every run has parse_fail 0.
- **Tables:** `outputs/mechanism/e1_readers/E1_E2_TABLES.md`, built by `outputs/mechanism/e1_readers/e_tables.py`
  (newest run with `report.txt` per cell; accuracy = mean of per-type accuracies, 50 rows per type per N; LoRA =
  mean of 3 seeds). Rows with an empty kept set are read with the question and no frame, as in the stored ladder.
- **E2, frozen 7B, free generation (the paper's reader), N = 8 / 16 / 32 / 64 / 128:**
  - 8 trigger types: stored oracle sets 0.782 / 0.750 / 0.680 / 0.610 / 0.465; oracle + first / last rule 0.982 /
    0.990 / 0.982 / 0.990 / 0.975. Stored gate sets 0.713 / 0.695 / 0.638 / 0.537 / 0.425; gate + first / last rule
    0.855 / 0.900 / 0.877 / 0.833 / 0.810.
  - 7 positional types: stored gate sets 0.663 / 0.734 / 0.663 / 0.706 / 0.626; with the question-index rule 0.826 /
    0.834 / 0.820 / 0.837 / 0.820 (`final_app` 0.00-0.56 -> 1.00). This rule is the oracle label by construction
    (`core/mmred.py: evidence_frames`): it is question parsing and says nothing about the probe.
  - 19 gateable types: gate 0.641 / 0.643 / 0.564 / 0.522 / 0.445 -> gate + rules 0.761 / 0.766 / 0.723 / 0.695 /
    0.679. All 24 types: gate 0.562 / 0.547 / 0.481 / 0.447 / 0.372 -> gate + rules 0.657 / 0.645 / 0.607 / 0.583 /
    0.557; oracle 0.634 -> 0.440, oracle + first / last rule 0.701 / 0.679 / 0.644 / 0.639 / 0.610; frozen plain
    0.515 -> 0.220; plain LoRA (3 epochs, every frame, cell B1) 0.798 / 0.725 / 0.606 / 0.518 / 0.426.
  - Reading: on the trigger types the error that remained behind a perfect gate was the read choosing the first /
    last among k kept frames (k grows with N). With one frame read the answer is right on 0.98 of rows at every N.
    What the gate still costs there (0.81-0.90 against 0.98) is that its first / last kept frame is not the
    oracle's (same frame on 275 of 400 rows at N = 128).
- **E1, the same kept sets under four readers, 19 gateable types:**
  - gate sets: 7B free 0.641 / 0.643 / 0.564 / 0.522 / 0.445; 7B constrained 0.678 / 0.676 / 0.599 / 0.540 / 0.449;
    32B constrained 0.718 / 0.705 / 0.644 / 0.611 / 0.553; LoRA 0.768 / 0.791 / 0.732 / 0.704 / 0.642.
  - gate sets + rules: 7B free 0.761 / 0.766 / 0.723 / 0.695 / 0.679; 7B constrained 0.786 / 0.795 / 0.758 / 0.729 /
    0.713; 32B constrained 0.802 / 0.811 / 0.777 / 0.749 / 0.736; LoRA 0.840 / 0.850 / 0.810 / 0.775 / 0.747.
  - the LoRA reading every frame (no gate): 0.836 / 0.760 / 0.634 / 0.555 / 0.467.
  - Reading: (a) the 32B behind the gate adds 0.03-0.10 over the 7B with the same readout (most at N = 128), and
    0.02 once the rules are on; part of the 32B's apparent gain over the stored ladder is the constrained readout
    (7B constrained - 7B free: +0.04 at N = 8, 0.00 at N = 128; +0.06-0.09 on positional types). (b) The LoRA is a
    better reader of the kept frames than either frozen model, and the gate helps the LoRA: behind the gate it is
    -0.07 at N = 8 (the gate's recall cost) and +0.03 / +0.10 / +0.15 / +0.18 at N = 16 .. 128 against itself on
    every frame. (c) With the rules, the frozen 7B behind the gate is at or above the every-frame LoRA from N = 16
    on the 19 types (0.766 vs 0.760, then +0.09 / +0.14 / +0.21) and from N = 32 on all 24 (0.607 vs 0.606, 0.583
    vs 0.518, 0.557 vs 0.426). (d) The four other gateable types (`crowd_count`, `steps_in_room`, `crowded_room`,
    `who_spend`) stay low under every reader, oracle sets included: at N = 128 7B 0.165, 32B 0.270, LoRA 0.300.
- **Limits.** The rules are written per question type and use MMReD's question templates; they are not learned
  and not tested on VNBench. Frozen cells are one deterministic run (a re-read of the same frames moved a group
  mean by at most 0.006); a group of 8 types is 400 rows per N. Whole-video types were not re-read.
- **Verdict.** No band (extension cells, Tal 2026-12-11). No stop condition. Open for Tal: whether the first / last
  rule enters the method (a mini-plan for a port into `experiments/select_frames.py`, after the running jobs) or is
  reported as an analysis of the read's k-wall; whether the question-index rule is reported at all.

## 2026-12-12 10:25 — Tal's decision on E2; trainer progress

- **Decision (Tal, 2026-12-12): the first / last rule stays an analysis, not part of the method.** No port into
  `experiments/select_frames.py`; `outputs/mechanism/e2_rules/build_rule_kept.py` and
  `outputs/mechanism/e1_readers/e_tables.py` stay prototypes beside their outputs. In the paper the E2 numbers
  support "the oracle read falls with N on the trigger types because the read must choose among k kept frames";
  the method row stays fence + probe gate + frozen re-read.
- **B1 8-epoch trainers, validation accuracy per finished epoch (600 rows), Restarts = 0 on all three:**
  seed 0 (350146) 0.700 / 0.750 / 0.750 / 0.762 / 0.752; seed 1 (350147) 0.613 / 0.717 / 0.723 / 0.677;
  seed 2 (349460) 0.698 / 0.698 / 0.732 / 0.732. About 8.6 h per epoch on seeds 0 and 1 and 9.9 h on seed 2:
  expected end 2026-12-13 about 12:00 (seeds 0, 1) and 19:00 (seed 2). The pass rule of 2026-12-10 11:30 is applied
  when they end, not before.

## 2026-12-12 11:13 — count-axis analysis of stored runs; RESULTS draft for Tal (no new job)

- **Tal 2026-12-12:** yes to (1) a draft of a rebuilt `RESULTS.md` as a separate file for review, (2) accuracy
  against the count from stored runs. Also standing: anything that could enter the method is put to Tal first.
- **Count axis (no GPU):** `outputs/mechanism/count_axis/COUNT_AXIS.md`, built by `count_tables.py` beside it from
  the stored MMReD ladder, the B1 3-epoch evaluations, the E1 runs, the stored VNBench plain / two-pass runs and
  the B3 32B runs. Rows = the count asked for, columns = N.
  - VNBench, plain 7B, `cnt_insert1`: k = 1 is 0.96 at every N; k = 4 falls 0.50 -> 0.04 (N = 8 -> 128); k = 5-6
    is 0.00 from N = 64. Gated: the same at every N; 0.85-0.94 for k = 1-4, 0.62 / 0.65 at k = 5 / 6.
    `cnt_edit1` gated: 0.92-1.00 for k = 1-6. 32B plain: the same pattern as the 7B plain, higher (k = 5: 0.20).
  - MMReD, oracle sets (gold = number of frames shown on `steps_in_room` and `crowd_count`): frozen 7B right at
    count 1 on `steps_in_room` (18 / 18) and on 1 of 250 `crowd_count` rows; 32B counts on `steps_in_room` at
    short N (count 5-8 at N = 8: 6 / 7; 9-16 at N = 16: 5 / 6; at N = 32: 7 / 19) and is right on no `crowd_count`
    row with count >= 2; LoRA on `crowd_count` 0.95 / 0.74 / 0.16 / 0.31 at count 1 / 2 / 3 / 4. Counts above 16:
    2 right of 530 rows over these cells. On `steps_in_room` the LoRA answers the step number of the last kept
    frame on 26 / 45, 38 / 72, 30 / 108, 34 / 141, 39 / 150 rows (N = 8..128, gold >= 2).
  - `rooms_visited`, LoRA on every frame: predicts "4" on 523 of 600 rows at N >= 16.
  - Reading: on VNBench the count wall behind the gate is mild in the tested range (k <= 6). On MMReD the count
    types fail at small counts for three different reasons per reader, and long-N cells are dominated by answers
    above 16; they are not a clean measurement of aggregation over many frames.
- **RESULTS draft:** `docs/RESULTS_DRAFT_2026-12-12.md` (untracked, for Tal's review; `RESULTS.md` untouched).

## 2026-12-12 11:24 — dataset screen (Tal: yes): HERBench / MINERVA gap from stored runs; benchmark search started

- **Tal 2026-12-12:** direction = find datasets where the fall with N is the main problem (not a fix for the count
  wall); start a benchmark search and the HERBench / MINERVA oracle-minus-plain gap. No GPU in either.
- **Benchmark search:** two web-research subagents running (natural-video benchmarks with evidence annotations;
  needle / multi-image benchmarks). Criteria: frame-level evidence labels, several evidence frames per question,
  plain falls with N while the evidence-only read does not, automatic scoring, data available now.
- **Gap table (stored runs of 2026-09-28 .. 2026-10-15):** `outputs/mechanism/dataset_screen/GAP_herbench_minerva.md`
  (script `gap_tables.py` beside it; paired bootstrap, 10,000 resamples).
  - HERBench, planted, 50 rows per task. Two tasks carry the whole fall with N, and both need several frames:
    `AC` (action count) P 0.68 / 0.66 / 0.58 / 0.46 / 0.30 at N = 8..128, E 0.68, T 0.04; at N = 64 (1 MP) O 0.70
    against P 0.30: +0.40 [+0.26, +0.54]. `TSO` (shot ordering, 4 evidence frames) P 0.60 / 0.50 / 0.42 / 0.36 /
    0.38, E 0.74, T 0.14; O 0.74 against P 0.38: +0.36 [+0.22, +0.50]. `FAM` +0.12 [+0.02, +0.24], `ASII` +0.08.
    The other seven tasks are flat in N: text-answerable (`AG*`, T 0.72-0.84) or not read on the evidence alone
    (`MEGL`, `MPDR`, `SVA`: E = T). Pooled O - P +0.07 [+0.03, +0.11].
  - The October union gate at N = 64: `TSO` 0.62 (between P 0.38 and O 0.74); `AC` 0.06 (it kept 0.08 frames per
    question: the threshold, fitted on three datasets, closed). Stored per-task probe AUC at L20 (5-fold by
    video): TSO 0.91, AC 0.70. A HERBench-only gate behind a two-pass read was never run.
  - Full HERBench lite_v2 has 144 `AC` and 152 `TSO` rows (158 `FAM`).
  - MINERVA, planted N = 64: pooled O - P +0.04 [0.00, +0.09]; `reading` +0.18 [+0.04, +0.32], `counting` +0.12
    [0.00, +0.24]. Evidence labels are parsed from reasoning traces (a lower bound). Not a dataset where the fall
    with N is the main problem.
- Reading: on natural video the same two task families as on VNBench (counting, ordering) fall with N and are
  recovered by the oracle read. What failed in October was the gate's recall and threshold transfer, not the read.

## 2026-12-12 11:32 — benchmark search returned (two subagents; no GPU)

- Reports kept as returned: `outputs/mechanism/dataset_screen/SEARCH_needle_multiimage_2026-12-12.md`,
  `outputs/mechanism/dataset_screen/SEARCH_natural_video_2026-12-12.md`. Numbers in them were read through a page
  summariser and are not verified against the PDFs: nothing from them is cited until checked.
- Candidates that pass the screen on paper: **LongVideoBench val + KFS-Bench segment labels** (1,291 labelled
  questions, 330 multi-scene; reported on Qwen2.5-VL-7B at 64 frames: uniform 59.5, evidence-only 81.6; 162 GB,
  gated, val only); **CG-Bench** (12,129 questions with clue intervals, 1,342 multi-clue; clue-only 43-58 % against
  31-45 % on the full video for other models; 411 GB); **Visual Haystacks** (images, yes / no; a published fall
  with the number of images on Qwen2-VL-7B; the 2-3 needle track is near chance on the evidence alone).
  **MLVU** action count / order matches VNBench's design but releases no insertion positions.
- Blocker for any new download: `/rg` has 81 GB free of 7.0 T (99 % full).
- Already landed and passing the screen: HERBench `TSO` / `AC` (entry above).
- Proposed to Tal (waiting for the word): step 1 = a HERBench-only gate behind the two-pass read on `TSO`, `AC`,
  `FAM`; step 2 = LongVideoBench + KFS labels if disk space is found.

## 2026-12-12 11:40 — cell D1 opened (Tal: go on step 1): HERBench-only gate behind the two-pass read; S0 submitted

- **D1 design.** HERBench lite_v2, tasks `TSO` (152 rows), `AC` (144; 128 / 141 at N = 8 / 16) and `FAM` (158),
  planted sampling, the 512 px frame set of the stored plain ladder (about the token budget of the VNBench runs, so
  N = 128 stays on a 40 GB card), N = 8..128. Readings: P plain; O oracle two-pass (`--arm gated --fast --two-pass`);
  G two-pass behind a gate fitted on HERBench only: L20 slot states of a planted N = 16 capture, 5 folds by video
  (68 videos), a row is read behind the gate that never saw its video (the C1 route: `gate_capture` ->
  `gate_folds` -> `gate_fit --save-gate` -> `select_frames gate` -> `evaluate --two-pass --kept-from`). Two
  training sets from the start: the three tasks, and all tasks with planted rows. No new code; new cell files only.
- **Pass rule (told to Tal):** G - P on `TSO` at N = 64 and 128 recovers at least half of O - P, paired interval
  excluding 0. `AC` is reported the same way; its stored probe AUC is 0.70, so it may fail on recall.
- **S0** `sbatch/mechanism/cells/s0_d1.txt` (dry-run read: 10 commands): the whole route on 12 rows per task at
  N = 16, plus the plain read and the fenced scan at N = 128 on 2 rows per task. **Job 352920** `s0_d1`, 2h_2g,
  1:30 h, a100-public / l40s-public / l40s-shared, log `logs/s0_d1-352920.out`, run dirs
  `outputs/_scratch/mechanism_s0/d1_herbench/`.

## 2026-12-12 11:52 — D1: S0 green (352920); full run submitted (352927-352932)

- **Clock note:** the four headings above this one (11:13 .. 11:40) were first written with guessed times two to
  three hours ahead; they now carry the commit times.
- **S0 (352920, n322, 6:57 min): CHAIN PASSED 10/10**, parse failures 0 in every read. Capture groups are video ids
  (23 videos over 36 rows); `gate_folds` and `gate_fit --save-gate` run inside a chain; `select_frames gate
  --folds-dir` wrote 36 rows and the two-pass read took them (the rest of the split counted as gate_skip 415).
  N = 16, 12 rows per task: P 17/36, O 25/36, G 18/36 (two gates fitted on about 18 rows each: no reading of G
  here). N = 128: the plain read is 23.5K-41.8K tokens and ran; the fenced scan ran (both on an L40S, 48 GB).
  One "Logging error" traceback in the log (a library warning written to a log stream that an earlier command
  without `--output` had closed): the command it belongs to finished and wrote its report; no such command order
  exists in the full-run read cells.
- **Fact about the tasks (corrects what Tal was told at 11:24):** `TSO` and `FAM` have 4 evidence moments in every
  question; `AC` asks for a count but 115 of its 144 questions have one evidence moment (k distribution 1: 115,
  2: 9, 3: 3, 4: 1, 5-8: 13, 9-11: 3). `TSO` is the multi-frame test; `AC` is mostly find-one-moment. Reported.
- **Full run**, `sbatch/mechanism/chain.sbatch`, frozen 7B, 512 px frames, every TSO / AC / FAM row (454; 451 at
  N = 16), partitions a100-public / l40s-public / l40s-shared unless noted:

  | job | name | cell file | QOS, wall | writes |
  |---|---|---|---|---|
  | 352927 | `d1_gates` | `cells/d1_herbench_gates.txt` | 12h_4g, 3 h | `d1_herbench/train/{three,all}_N16`, `d1_herbench/gates/{three,all}/seed0` |
  | 352928 | `d1_N8` | `cells/d1_herbench.txt`, N=8 | 12h_4g, 3 h | `d1_herbench/N8/{P,O,capture,select,G_three,G_all}` |
  | 352929 | `d1_N16` | same, N=16 | 12h_4g, 3 h | `d1_herbench/N16/...` |
  | 352930 | `d1_N32` | same, N=32 | 24h_1g, 4 h | `d1_herbench/N32/...` |
  | 352931 | `d1_N64` | same, N=64 | 24h_1g, 6 h | `d1_herbench/N64/...` |
  | 352932 | `d1_N128` | same, N=128 | 24h_1g, 10 h, l40s only (the smoke proved 48 GB) | `d1_herbench/N128/...` |

  The five read jobs wait on `--dependency=afterok:352927`. If a gates command fails they never start
  (reason DependencyNeverSatisfied): cancel, fix, resubmit.

## 2026-12-12 13:05 — D1: gates fitted (352927 COMPLETED, 1:02 h, n322, chain 14/14); read jobs starting

- Training captures: `d1_herbench/train/three_N16` 451 rows (5,328 + held-out frames), `train/all_N16` 1,820 rows.
  Ten gates: `d1_herbench/gates/{three,all}/seed0/fold{0..4}.npz`.
- `gate_fit`'s own held-out report per fold (a validation split inside each fit, not the fold's held-out videos):
  three-task set, fold 0: AUC 0.83, recall 0.49, specificity 0.91 at the default threshold; all-task set, fold 0:
  AUC 0.75, recall 0.48, specificity 0.86. The probe on HERBench is far weaker than on VNBench (0.999) or MMReD
  (0.998); the reads decide what that costs.
- Start checks: 352927, 352928 (`d1_N8`, n310, 13:00), 352929 (`d1_N16`, n310, 13:00): `verify_submit.sh` PASS.
  352930-32 pending on Resources / Priority.

## 2026-12-12 13:27 — D1: all five read jobs running, command lines verified

- 352928 `d1_N8` and 352929 `d1_N16` 13:00 n310 · 352930 `d1_N32` 13:04 n321 · 352931 `d1_N64` 13:16 n311 ·
  352932 `d1_N128` 13:26 n321. `verify_submit.sh` PASS on each (`--frame-set 512`, the job's `--n-frames`).
- n321 is an owner node: a preempted chain requeues and skips the commands that hold `.chain_done`.

## 2026-12-12 17:25 — D1 landed (352927-352932): on HERBench the oracle read is flat in N; the HERBench-only gate recovers about half of it on TSO and misses the pass rule at N = 128

- **Jobs:** all COMPLETED, every chain 7/7 (gates 14/14): `d1_N8` 0:28 h n310 · `d1_N16` 0:48 h n310 · `d1_N32`
  0:58 h n321 · `d1_N64` 1:53 h n311 · `d1_N128` 3:32 h n321. No preemption. 8.6 GPU-hours with the gates job.
  Every read: parse failures 0, no row too long, one run dir per cell.
- **Table:** `outputs/mechanism/d1_herbench/D1_TABLES.md` (script `d1_tables.py` beside it; paired bootstrap over
  rows, 10,000 resamples). Rows: TSO 152, FAM 158, AC 128 / 141 / 144 / 144 / 144.
- **The screen on every row (frozen 7B, 512 px frames, N = 8 / 16 / 32 / 64 / 128):**
  - `TSO` P 0.559 / 0.441 / 0.342 / 0.296 / 0.309; O 0.697 / 0.697 / 0.691 / 0.697 / 0.691.
  - `AC` P 0.688 / 0.631 / 0.597 / 0.424 / 0.292; O 0.906 / 0.844 / 0.819 / 0.826 / 0.819.
  - `FAM` P 0.722 / 0.639 / 0.633 / 0.595 / 0.601; O 0.722 at every N.
  - O - P at N = 128: TSO +0.382 [+0.289, +0.467], AC +0.528 [+0.444, +0.611], FAM +0.120 [+0.044, +0.196].
  The plain read falls with N and the read of the true evidence frames does not: on natural video too, the fall
  is removed by hiding the other frames.
- **The gates (seed 0, 5 folds by video):**
  - `TSO`, all-task gate: 0.559 / 0.572 / 0.586 / 0.507 / 0.487; G - P +0.000, +0.132 [+0.039, +0.224], +0.243
    [+0.158, +0.329], +0.211 [+0.118, +0.303], +0.178 [+0.105, +0.257]; share of O - P 0.00 / 0.51 / 0.70 / 0.52 /
    0.47. Three-task gate: 0.487 / 0.520 / 0.500 / 0.461 / 0.447; share at N = 64 / 128 0.41 / 0.36.
  - `AC`: below the plain read at N <= 32 (all-task gate -0.234, -0.142, -0.097), level at 64, +0.181 [+0.097,
    +0.264] at 128 (share 0.34). The gate keeps nothing on 51 of 128 rows at N = 8 and misses 1.1 of 1.8
    evidence frames at long N.
  - `FAM`: below plain at N = 8 (-0.127), within noise of plain from N = 16; misses 1.9-2.2 of 4 evidence frames.
  - What the gates do per question on `TSO`: miss 0.7-0.8 of the 4 evidence frames at every N and keep false
    frames in proportion to N (all-task gate 0.4 / 1.0 / 3.1 / 7.0 / 14.3). The gated read is flat in N like the
    oracle's, at a lower level.
- **Verdict against the pass rule** (TSO, N = 64 and 128, G - P at least half of O - P, interval excluding 0):
  the all-task gate meets it at N = 64 (share 0.52) and misses it at N = 128 (0.47); the three-task gate misses
  it at both. Every TSO interval from N = 16 on excludes 0 for the all-task gate. **Not passed as stated.**
- **Reading.** HERBench `TSO` and `AC` are a second dataset, on natural video, where the fall with N is the main
  problem (oracle evidence). What limits the method there is the probe: evidence in natural video is found at AUC
  0.92-0.96 (TSO) and 0.73-0.81 (AC), against 0.999 on VNBench, and a fixed threshold lets false frames grow with N.
  One fold seed; no claim on spread yet.
- Open for Tal (nothing is changed without the word): report HERBench as oracle evidence for the mechanism with the
  gate as a partial result, or work on the gate for natural video (which would touch the method).

## 2026-12-12 17:45 — Tal: log the HERBench oracle evidence; explore the gate on natural video. Stage A (CPU) submitted

- **Tal 2026-12-12:** "these results are very promising i think we should log this oracle evidence for the mechanism
  but also explore on the gate for the natural [video]". Done now: the oracle table and the partial gate result are
  in the RESULTS draft (`docs/RESULTS_DRAFT_2026-12-12.md`, section 3 and the limits). `RESULTS.md` itself is not
  touched: its rebuild waits for Tal's review of the draft (asked again).
- **Where the gated read loses on `TSO`** (all-task gate, from the stored `eval.csv`): at N = 128, questions with
  every evidence frame kept (71) score 0.51 against the oracle's 0.70 on the same rows; with one frame missed (57)
  0.56 against 0.70; with two or more missed (24) 0.25 against 0.62. Inside "nothing missed", 0-2 false frames give
  0.88-1.00 (10 rows over N = 64, 128) and 3 or more give 0.38-0.60. Both errors cost; false frames cost as much
  as misses. On `AC`, rows whose one labelled frame is missed still score 0.53 at N = 128 (plain 0.29): the kept
  "false" frames often sit next to the labelled moment, so the point labels under-count the evidence there.
- **Record from October that bounds the options** (memory + `docs/GATE_DESIGN_2026-10-14.md`): the HERBench probe
  has no better layer (AUC plateau L21-28); action tasks stay at 0.72-0.76 at every layer on single frames;
  an MLP head adds 0.2 pt; rank-and-extend reads lost to the threshold on VNBench; ranking transfers, a threshold
  does not; clip units lifted the model's own yes / no AUC on `AC` 0.67 -> 0.76.
- **Stage A (CPU, no method change, no GPU): keep rules on the fitted probe's scores.**
  `outputs/mechanism/d1_herbench/gate_rules/rule_frontier.py` scores every frame of the five test captures with its
  video's held-out all-task gate and applies: the fitted threshold (anchor: must equal `select_frames`' kept sets),
  thresholds 1 / 2 / 3, a prior-shifted threshold ln(N / 16) (fitted at N = 16; with a fixed number of evidence
  frames the prior odds fall as 1 / N), top-4 / top-8, a per-question z-score rule, and "keep at least the best
  frame" variants. Output: `gate_rules/all_seed0/RULES.md`, `scores.npz`, `kept/<rule>/N<N>.csv` (ready for
  `evaluate.py --kept-from`). New wrapper `sbatch/mechanism/cpu_script.sbatch` (one CPU script through
  `run_logged`). **Job 353183** `d1_rules`, cpu-amd, 4h_0g, 1 h; pending on `QOSGrpCpuLimit` at submission.
- Stages proposed to Tal, not started: B = re-read the kept sets of the two or three best rules (GPU, about
  1-2 h); C = a probe on clip units for the action tasks (touches `core/`: mini-plan first).

## 2026-12-12 17:55 — Tal: run the re-reads after stage A; mini-plan for a clip-unit probe shown (waiting for OK)

- **Tal 2026-12-12:** "yeah you can run option 2 after option 1 if need, show me the mini plan for option 3".
  Stage B (two-pass reads of the best keep rules, about 1-2 GPU-hours) is authorised once stage A lands. Stage A
  (job 353183) is still pending on `QOSGrpCpuLimit` (the CPU QOS group limit; other users queue on it too).
- **Mini-plan shown to Tal (nothing written under `core/` / `experiments/` until the OK): a probe that sees motion.**
  - Design: in the fenced scan a block holds a clip of 3 frames (the planted frame and the frames 1 s before and
    after it) and the probe reads the state at the end of the clip; kept blocks are re-read as today (the centre
    frames only, packed, official layout), because the stored evidence-only reads show clips hurt the count read
    (`AC` E 0.68 on frames, 0.46 on 3-frame clips) while they help detection (own yes / no AUC on `AC` 0.67 ->
    0.76, `FAM` 0.63 -> 0.67, `FOM` 0.61 -> 0.67; August probe d' 1.08 -> 1.43 on the old lite set).
  - Modules: (1) `core/data/video_prep.py` + `experiments/prepare_video.py`: a stage that stores, for the 512 px
    set, the two neighbours of every pool and evidence frame (CPU; about 3 GB); (2) `core/data/videoqa.py`: a
    planted sample carries each block's frame paths beside its centre frames; (3) `core/fastpath.py`: a block of c
    frames in the batched path (template, block embeddings, slot = the last frame's end token), and
    `core/fence.py`: the same grouping on the dense path so that the two stay pinned to each other;
    (4) `experiments/gate_capture.py`: `--block-frames`; `evaluate.py`, `select_frames.py`, `gate_fit.py`
    unchanged; (5) tests: c = 1 byte-identical to today's goldens, c = 3 batched = dense on the tiny model.
  - Run: neighbours prep (CPU), S0, training capture at N = 16 (all tasks) and test captures N = 8..128 (three
    tasks) with clip blocks (3x the scan tokens of D1), same folds, fits, selection, two-pass reads: about
    12-15 GPU-hours.
  - Decision rule: held-out probe AUC on `AC` and `FAM` up by at least 0.05 against the single-frame probe on the
    same folds, and the gated read on `AC` no longer below plain at N <= 32; otherwise the option is closed.
  - Prior: a modest gain on the action tasks, none expected on `TSO` (shots, not actions).

## 2026-12-13 02:45 — D1 stage A landed (353183); stage B submitted (353918)

- **Tal 2026-12-12 evening:** the clip-unit plan waits for the results of the keep rules and their re-reads.
- **Stage A** (job 353183 ran 02:35 after nine hours behind `QOSGrpCpuLimit`; 8 s on n322):
  `outputs/mechanism/d1_herbench/gate_rules/all_seed0/RULES.md`. Anchor: the rule `fixed` equals the stored
  `select_frames` kept sets on every row at every N (438 / 451 / 454 / 454 / 454).
  - Ranking AUC of the held-out scores, flat in N: `TSO` 0.92-0.93, `AC` 0.75-0.76, `FAM` 0.72-0.73.
  - No rule dominates: each trades false frames for missed ones along one frontier. `TSO` at N = 128, frames
    kept / false / missed per question: fitted threshold 17.5 / 14.3 / 0.7; ln(N / 16) shift 13.4 / 10.4 / 1.0;
    threshold 3: 11.7 / 8.8 / 1.1; top-8: 8.0 / 5.3 / 1.3; top-4: 4.0 / 2.0 / 2.0. Covering all four evidence
    frames in more than half of the questions costs at least 14 false frames at N = 128.
  - "Keep at least the best frame" removes the empty kept sets (`AC`: 40 % of questions at N = 8, 23 % at 16).
- **Stage B** (authorised): the two-pass read of three rules' kept sets, 454 rows, N = 8..128, 15 short reads in
  one chain: `shift_min1`, `fixed_min1` (what "never empty" alone is worth), `top8` (a fixed budget; at N = 8
  it is every frame). Cell `sbatch/mechanism/cells/d1_rules.txt` (dry-run read), **job 353918** `d1_rules_read`,
  12h_4g, 3 h, a100-public / l40s-public / l40s-shared, log `logs/d1_rules_read-353918.out`, run dirs
  `outputs/mechanism/d1_herbench/rules/<rule>/N<N>/`. No separate smoke: the same command as the G reads of D1
  with another kept file; the first read's report is checked when it lands.

## 2026-12-13 04:30 — D1 stage B landed (353918): "never empty" is the one rule that matters; the threshold shift and top-8 change nothing measurable

- **Job 353918** `d1_rules_read` COMPLETED, 1:46 h on n309, chain 15/15, `verify_submit.sh` PASS, parse failures 0
  and no row too long in all 15 reads. Table: `outputs/mechanism/d1_herbench/rules/RULES_READ.md` (script
  `gate_rules/rules_read_tables.py`; paired bootstrap over rows).
- **Accuracy, N = 8 / 16 / 32 / 64 / 128** (P plain, G_all the fitted threshold of D1, O oracle):
  - `AC`: P 0.688 / 0.631 / 0.597 / 0.424 / 0.292; G_all 0.453 / 0.489 / 0.500 / 0.458 / 0.472; fitted threshold +
    never empty 0.812 / 0.695 / 0.618 / 0.507 / 0.507; ln(N / 16) threshold + never empty 0.766 / 0.695 / 0.688 /
    0.528 / 0.549; top-8 0.688 / 0.603 / 0.549 / 0.472 / 0.389; O 0.906 / 0.844 / 0.819 / 0.826 / 0.819.
    Never-empty against G_all: +0.359 [+0.27, +0.45] at N = 8, +0.206, +0.118, +0.049, +0.035 (every interval
    excludes 0). Against plain: +0.125 [+0.05, +0.20] at N = 8, +0.064, +0.021, +0.083, +0.215 [+0.13, +0.30].
    The gate on `AC` was below plain only because 40 % of its kept sets were empty at N = 8 (question-only reads).
  - `TSO`: 0.559 / 0.572 / 0.592 / 0.507 / 0.487 (never empty = G_all: no empty sets there); shift 0.586 / 0.572 /
    0.553 / 0.526 / 0.493; top-8 0.559 / 0.553 / 0.539 / 0.520 / 0.520; O 0.69-0.70. No rule differs from G_all
    beyond noise (largest: top-8 +0.033 [-0.04, +0.11] at N = 128). The frontier of stage A is flat for the read.
  - `FAM`: every rule within 0.02 of G_all except top-8 at N = 8 (= the plain read); the gate equals plain from
    N = 16 and the oracle gain (+0.12) is not touched.
  - Pooled: P 0.655 / 0.570 / 0.524 / 0.441 / 0.405; G_all 0.541 / 0.563 / 0.562 / 0.540 / 0.526; shift + never
    empty 0.644 / 0.625 / 0.615 / 0.570 / 0.553 (against plain -0.011 [-0.06, +0.03], +0.055, +0.090, +0.130,
    +0.148 [+0.10, +0.19]); O 0.767 / 0.752 / 0.742 / 0.747 / 0.742.
  - The ln(N / 16) shift against the fitted threshold, both never empty, pooled: -0.002, 0.000, +0.011, +0.018,
    +0.015, every interval holding 0.
- **Reading.** (1) One zero-parameter rule, "keep the best frame when nothing passes", removes the gate's loss at
  short N and puts it at or above plain at every N on `AC` and pooled. (2) Nothing done to the threshold moves
  `TSO`: with a ranking AUC of 0.92 the read gets the same from 8 kept frames as from 17. The pass rule on `TSO`
  stays unmet as a clean result (top-8 reaches 0.56 / 0.55 of the oracle gain at N = 64 / 128, a post-hoc pick
  within noise of G_all). (3) What is left against the oracle (0.55 vs 0.74 pooled at N = 128) is the probe's
  ranking of natural evidence: `AC` 0.75, `FAM` 0.72, `TSO` 0.92.
- **Open for Tal:** whether "never empty" enters the method's keep rule (it would need its effect checked on VNBench
  and MMReD first: an analysis of stored captures plus short reads); whether the clip-unit probe is worth two days.

## 2026-12-13 10:25 — Tal: "never empty" does NOT enter the method; why is the probe weak? AC caveat found; probe diagnostics queued

- **Tal 2026-12-13:** "no i dont want to enter never empty, i want to understand why the probe acc on the tasks is
  not good in the first place? how can we improve it? you sure it wont help to change the architecture of the
  gating?" The rule stays an analysis row. The clip-unit plan is still on hold.
- **Correction of two things told to Tal.** (1) "October showed an MLP head adds almost nothing on HERBench": the
  MLP test (D2 / F12) was on VNBench and on the 3B's MMReD capture, not on HERBench; on HERBench only the layer
  sweep and the pooled-token readout were tested. (2) The `AC` oracle and "never empty" numbers are not what they
  looked like, see next item.
- **`AC` is answered by counting the frames shown.** From the stored reads: the oracle's answer equals the number
  of frames it reads on 116 of 128 rows (N = 8) and 118 of 144 (N = 128); with gold count 1 and one frame kept,
  the fitted-threshold-never-empty read is right on 0.97 of rows when the frame is the evidence (32 rows) and on
  0.93 when it is another frame (54 rows). 115 of 144 `AC` rows have count 1, so "keep one frame" gives the
  majority answer: the never-empty gain on `AC` (0.45 -> 0.81 at N = 8) is that, not detection. The oracle's
  +0.53 on `AC` therefore says little about the mechanism (the kept-set size carries the answer). HERBench's
  oracle evidence rests on `TSO` (+0.38) and `FAM` (+0.12). The RESULTS draft now says so; the same caveat applies
  to every counting task read behind an oracle (VNBench `cnt_*`, MMReD counts) and is added there.
- **What each task asks of a single frame** (`data/herbench_v2/json/test.json`): `TSO` lists four scene
  descriptions of a trailer and asks for their order: a frame is evidence when it matches any of the four.
  `AC`: "How many times does the action-object pair 'close empty bag' occur": evidence = one still 0.3 s after
  each occurrence, in a 3-35 minute egocentric kitchen video. `FAM`: "Which of the following actions did NOT
  occur", five actions listed: evidence = one still per true action. Stored fits (September / October, 5 folds by
  video): the model's own yes / no per frame is no better than the probe on `TSO` / `FAM` (0.70 / 0.75) and a
  little better on `AC` (0.79-0.84 against 0.77-0.78); pooled image tokens add nothing; an unfenced
  question-first scan gives FAM 0.89 / FOM 0.91 / ASII 0.92 at L20 but a position-only probe already gives
  0.82 / 0.84 / 0.87 there (the evidence sits at predictable positions), and it is worse on TSO (0.80) and AC (0.65).
- **Probe diagnostics (CPU, stored captures, no method change):**
  `outputs/mechanism/d1_herbench/probe_diag/probe_diag.py` (logic-tested on synthetic arrays), same folds, scored on
  held-out videos at N = 16 and 128, per task, pooled and within-question ranking AUC: the D1 fit; its in-sample
  AUC (generalisation gap); C = 0.01 / 0.1; a quarter / half of the training videos (learning curve); a
  task-specific fit; states centred on the question's mean state (a relational feature); PCA-256; an MLP head; an
  MLP on [frame, question mean, difference]. **Job 354100** `d1_probe_diag`, cpu-amd, 4h_0g, 8 cores, 4 h; pending
  on `QOSGrpCpuLimit` at submission. Output `probe_diag/run1/PROBE_DIAG.md`.

## 2026-12-13 10:31 — probe diagnostics moved to a GPU node (Tal: "yeah do that")

- 354100 (cpu-amd, never started: `QOSGrpCpuLimit`) cancelled. **Job 354105** `d1_probe_diag`: the same script and
  output (`probe_diag/run1`) through `sbatch/mechanism/cpu_script.sbatch` with `--gres=gpu:1 --qos=12h_4g
  --time=04:00:00 --cpus-per-task=8 --mem=32G` on a100-public / l40s-public / l40s-shared. The GPU is held for the
  node's CPUs only (expected 1-2 h); log `logs/d1_probe_diag-354105.out`.

## 2026-12-13 10:45 — probe diagnostics queued on both queues (Tal: the first one wins, cancel the other)

- **Job 354107** `d1_probe_diag_cpu` (cpu-amd, 4h_0g, 8 cores, 4 h) -> `probe_diag/run1_cpu`, beside 354105 (GPU node)
  -> `probe_diag/run1`. Separate output folders so that a simultaneous start cannot collide. A watcher cancels
  the other job as soon as one of them is RUNNING; if the running one fails, the diagnostics are resubmitted.

## 2026-12-13 11:51 — probe diagnostics landed (354105): the D1 probe is under-regularised; a second head adds nothing

- **Race:** 354105 (GPU node, n308) started 11:16 and finished in 0:32 h; 354107 (cpu-amd) was cancelled by the
  watcher at that start. Table `outputs/mechanism/d1_herbench/probe_diag/run1/PROBE_DIAG.md`.
- **Held-out ranking AUC at N = 128, TSO / FAM / AC** (pooled; the within-question AUC moves the same way):
  - the D1 fit (z-score, logistic, C = 1): 0.917 / 0.717 / 0.756; **on its own training videos (N = 16): 0.999 /
    0.986 / 0.970**. The probe separates its training videos almost perfectly and loses 0.08-0.27 on new ones.
  - stronger regularisation: C = 0.1: 0.930 / 0.743 / 0.797; C = 0.01: 0.947 / 0.776 / 0.841.
  - 256 principal components, then the same logistic: 0.951 / 0.790 / 0.855.
  - MLP head on those components: 0.947 / 0.796 / 0.856; MLP that also sees the question's mean state: 0.952 /
    0.802 / 0.859. Neither is above the linear fit on the same components.
  - states centred on the question's mean: 0.910 / 0.713 / 0.724 (worse).
  - fitted on a quarter / half of the training videos: 0.918 / 0.683 / 0.739 and 0.914 / 0.704 / 0.709: no steep
    learning curve at C = 1.
  - fitted on the scored task only: 0.945 / 0.724 / 0.816.
- **Reading.** The weak probe of D1 is first of all an over-fitted one: 3,584 features, about 23,000 training
  frames from 54 videos, C = 1. The same linear probe with more regularisation gains +0.03 (TSO), +0.06-0.07 (FAM),
  +0.09-0.10 (AC) held-out AUC. A non-linear or a relational head adds nothing beyond that on these states.
- **Caution:** C = 0.01 and 256 components were read off the held-out videos. **Job 354124** `d1_probe_sweep`
  (`probe_diag/probe_sweep.py`, same wrapper on a GPU node, 4 h wall, expected under 1 h): the C grid 1 .. 1e-4, 32 ..
  512 components, a task-specific fit at C = 0.01, and a **nested** row where C is chosen per fold on a fifth of
  its training videos only. Output `probe_diag/sweep1/PROBE_SWEEP.md`.

## 2026-12-13 12:32 — nested sweep landed (354124); regularised gates and their re-read submitted (354164)

- **Tal 2026-12-13:** "yeah do that" (refit the gates with the strength chosen inside the folds and re-read).
- **Sweep** (354124, 0:37 h on n308): `outputs/mechanism/d1_herbench/probe_diag/sweep1/PROBE_SWEEP.md`. Held-out
  ranking AUC at N = 128, TSO / FAM / AC: C = 1: 0.917 / 0.717 / 0.756; 0.1: 0.930 / 0.743 / 0.797; 0.01: 0.947 /
  0.776 / 0.841; 0.001: 0.956 / 0.797 / 0.865; 0.0003: 0.955 / 0.799 / 0.866; 0.0001: 0.954 / 0.795 / 0.862.
  Principal components 32 .. 512: 0.944-0.953 / 0.769-0.794 / 0.836-0.855 (no better than a small C).
  **Nested row** (C chosen per fold on a fifth of its training videos: 0.001, 0.001, 0.0001, 0.0001, 0.0003):
  0.956 / 0.795 / 0.866, the same as the best fixed value, so the gain is not a selection effect. Task-specific
  fit at C = 0.01: 0.952 / 0.766 / 0.852.
- **Strength for the gates:** the inner-validation AUC averaged over the five folds is highest at C = 0.0003
  (0.857; 0.001: 0.855; 0.0001: 0.855; 1: 0.757): a choice made on training videos only.
- **Job 354164** `d1_regularised`: `sbatch/mechanism/cells/d1_regularised.txt` with PROBE_C=0.0003 (dry-run read, 16
  commands): the same deal of videos into folds, `gate_fit.py --C 0.0003 --save-gate` per fold, `select_frames
  gate` on the stored test captures with the method's own rule (score > 0), the two-pass read at N = 8..128.
  12h_4g, 3 h, a100-public / l40s-public / l40s-shared; log `logs/d1_regularised-354164.out`; outputs
  `d1_herbench/gates/all_C0.0003/seed0`, `d1_herbench/regularised/C0.0003/{select,G}/N<N>`.
- Risk noted before the result: a strongly regularised logistic is less confident, so at the unchanged cut
  (probability 0.5) it may keep fewer frames; the selection reports are read first.

## 2026-12-13 13:03 — D1 regularised gates landed (354164): better kept sets, the same accuracy; TSO needs the exact set. B1: two trainers ended, evaluations submitted

- **Job 354164** `d1_regularised` COMPLETED, 0:20 h on n321, chain 16/16, parse failures 0. `verify_submit.sh`
  printed MISSING for `--C 0.0003` because it reads the chain's first command (`gate_folds.py`); the log holds
  the flag on all five `gate_fit.py` lines (checked by hand), no DRY_RUN line. Saved gates: |w| 0.51 against 27.2
  at C = 1. Table `outputs/mechanism/d1_herbench/regularised/REGULARISED.md` (script
  `gate_rules/regularised_tables.py`).
- **Kept sets at the method's cut (score > 0), TSO, per question, N = 8 / 16 / 32 / 64 / 128:** C = 1: false 0.4 /
  1.0 / 3.1 / 7.0 / 14.3, missed 0.7 at every N; C = 0.0003: false 0.2 / 0.6 / 1.8 / 4.1 / 8.6, missed 0.6. Fewer
  false frames and no more misses. On `AC` the less confident probe keeps nothing on 108 / 105 / 99 / 81 / 65
  questions (C = 1: 51 / 33 / 20 / 8 / 5); on `FAM` 23 / 20 / 11 / 9 / 4.
- **Accuracy:** `TSO` 0.539 / 0.546 / 0.526 / 0.520 / 0.526 (C = 1: 0.559 / 0.572 / 0.586 / 0.507 / 0.487; O 0.69-0.70;
  P 0.559 -> 0.309); against the C = 1 gate -0.020, -0.026, -0.059, +0.013, +0.039, every interval holding 0.
  Against plain at N = 64 / 128: +0.224 [+0.132, +0.316] / +0.217 [+0.132, +0.303] = 0.56 / 0.57 of the oracle
  gain: above the one-half line of the pass rule, as the third gate variant tried and not distinguishable from
  the first. `FAM` 0.58-0.61 (no change). `AC` 0.164 / 0.184 / 0.201 / 0.264 / 0.243 (empty kept sets = question-only
  reads; the count caveat of 10:25 applies anyway). Pooled 0.445-0.465, below the C = 1 gate by 0.06-0.11.
- **Why the better probe does not read better: `TSO` wants the exact set.** Every stored reading of `TSO` on one
  list (REGULARISED.md, part 2): exact set (oracle) 0.69-0.70; 0.2-1.0 false frames with 0.6-0.7 of the four
  evidence frames missed 0.54-0.59; 4 false, none missed (the plain read at N = 8) 0.56; 4-9 false 0.52-0.55; 12
  false, none missed (plain N = 16) 0.44; 14 false 0.49; 28 / 60 / 124 false (plain) 0.34 / 0.30 / 0.31. One
  missed frame or four extra frames each cost about 0.14, and from there the curve is shallow: every gate variant
  lands at 0.49-0.59. Reaching the oracle needs the exact four frames on most questions; at N = 128 that is a
  per-frame error near 0.3 %, which the VNBench probe has and no probe fitted on these states has here (the
  exact-set rate of the regularised gate is 1.8 % at N = 128).
- **Reading for the paper:** the plain reads and the gated reads of `TSO` lie on one curve of accuracy against the
  number of non-evidence frames read. That is the mechanism seen from the gate's side: false positives dilute
  like fillers do.
- **B1.** Trainers 350146 (seed 0) and 350147 (seed 1) COMPLETED 12:09 / 12:38 (2-21:00 and 2-21:28 h). Validation
  accuracy by epoch (600 rows): seed 0: 0.700 / 0.750 / 0.750 / 0.762 / 0.752 / 0.772 / 0.778 / 0.742, best epoch 7
  of 8; seed 1: 0.613 / 0.717 / 0.723 / 0.677 / 0.735 / 0.778 / 0.748 / 0.770, best epoch 6 of 8. On both the best
  epoch is not the last: the rule of 2026-12-10 11:30 calls them not undertrained. Seed 2 (349460) has one epoch
  left (0.698 / 0.698 / 0.732 / 0.732 / 0.792 / 0.733 / 0.762 so far). Evaluations of the saved (best-epoch)
  adapters on the full test splits, `sbatch/mechanism/b1_eval.sbatch` (dry-run read), a100-public / l40s-public,
  12 h wall: **354175** `b1_ev8_s0` (N = 8..64, 24h_4g), **354176** `b1_ev8_s0_N128` (24h_1g), **354177**
  `b1_ev8_s1`, **354178** `b1_ev8_s1_N128` -> `outputs/mechanism/b1_lora/eval_ep8/seed<s>/`; logs
  `logs/<name>-<job>.out`. Seed 2 follows when its trainer ends.

## 2026-12-13 16:40 — Tal: "is there no way to have a gate that reaches the oracle?" Two more checks on stored data

- **Where the gates' false frames are (run on the login node: it reads json and csv only), N = 128, share of kept
  non-evidence frames within 2 / 5 / 10 s of an evidence moment of the same question** (in brackets the same share
  among every non-evidence frame of the sample): `TSO` regularised gate 0.20 / 0.39 / 0.61 (0.09 / 0.25 / 0.49),
  D1 gate 0.16 / 0.33 / 0.58; `FAM` 0.02 / 0.08 / 0.16 (0.01 / 0.03 / 0.06); `AC` 0.01 / 0.11 / 0.25 (0.00 / 0.02 /
  0.05). The false frames are enriched near the evidence (about twice the base rate on `TSO`), but four in five
  of them on `TSO` and nearly all on `FAM` / `AC` are more than 2 s away: the misses are not label noise around
  the annotated moments.
  **This corrects the entry of 2026-12-12 17:45**, which guessed that on `AC` "the kept false frames often sit next
  to the labelled moment": they do not (9 % within 10 s for the D1 gate); the `AC` reads are explained by the
  count of frames shown (entry of 2026-12-13 10:25).
- **Learning curve at the tuned regularisation** (`probe_diag/data_limit.py`, part A; the curve of run1 was at
  C = 1, where over-fitting hides the effect of data): C = 0.0003 and 0.003, 1/8 .. all of each fold's training
  videos, held-out AUC at N = 128. **Job 354628** `d1_data_limit` (same wrapper on a GPU node, 3 h wall, expected
  about 20 min) -> `probe_diag/data_limit1/DATA_LIMIT.md`.

## 2026-12-13 17:17 — learning-curve job requeued on faster queues

- 354628 (12h_4g) had not started after four hours and the scheduler's estimate had moved to 2026-12-16 (five of
  our jobs are running: the B1 evaluations and the last trainer). Cancelled. The same script, part A only, on two
  queues, the first to start wins (Tal's rule of 10:40 for these analysis jobs): **354720** `d1_data_limit` on a GPU
  node with `--qos=2h_2g --time=01:30:00` -> `probe_diag/data_limit1`; **354721** `d1_data_limit_cpu` on cpu-amd
  (4h_0g, 2 h) -> `probe_diag/data_limit1_cpu`. Part B (where the false frames are) is already in STATE.

## 2026-12-13 17:23 — Tal questions the gate's design ("so basic and arbitrary ... shouldn't we rethink the gating?")

- **Tal 2026-12-13:** the gate should ideally look at each frame, at the question and at the other frames before
  deciding; "i just feel like we are missing something". No decision yet; options put to Tal, nothing started.
- **Fact added for that discussion (stored D1 scores, C = 1, N = 128; read on the login node from `scores.npz`):**
  how many top-scoring frames hold every evidence frame of a question. `TSO`: top-4 0.01 of questions, top-8
  0.25, top-16 0.44, top-32 0.65, top-64 0.89; the lowest-ranked evidence frame sits at rank 19 (median), 40
  (75th percentile), 71 (90th). `FAM`: top-32 0.14, top-64 0.45; median rank of the lowest evidence frame 71 of
  128. `AC`: top-32 0.57. Some evidence frames are not near the cut at all: seen alone, they do not look relevant
  to the probe.
- **What the record says about a gate that sees other frames:** (a) a head over the isolated frame states plus the
  question's mean state adds nothing (probe_diag run1); (b) a probe on an unfenced question-first scan (September,
  planted N = 8 + 16, L20, 5 folds by video): FAM 0.89 / FOM 0.91 / ASII 0.92 against 0.71 / 0.70 / 0.73 fenced,
  but a position-only probe already gives 0.82 / 0.84 / 0.87 there, and it is worse on TSO (0.80 against 0.91) and
  AC (0.65 against 0.70); (c) October: a set gate and rank-and-extend gave nothing on VNBench, where the pointwise
  probe is already at 0.999.
- **Designs named to Tal:** sub-query gate (one scan per listed item, best frame per item); grouped gate (frames
  judged in small groups where they see each other); shortlist then joint re-rank; model-as-judge on small groups.
  Each touches the method and `core/`: a mini-plan and Tal's OK come first.

## 2026-12-13 17:55 — literature check returned: no published selector reaches the oracle on natural video (0-40 % of the gain)

- **Tal 2026-12-13 (two messages):** can the simple gate give real results on more datasets; how will professors
  react to a simple gate that works on some tasks only; "isnt this claim trivial tho?" (the one-sentence mechanism
  claim). Answered: the sentence is near-trivial as worded, the content is the measured law, the exclusions and the
  exponent it predicts; told Tal that whether that is enough for ICML is a judgement I cannot make for him.
- Two web-research subagents (cut off once by a usage limit, resumed): frame selectors against oracles (returned),
  Visual Haystacks details (running).
- **Report:** `outputs/mechanism/dataset_screen/SEARCH_frame_selectors_vs_oracle_2026-12-13.md` (numbers read
  through a page reader; some derived by the subagent; none cited before a check against the PDFs). Its content:
  - where a paper reports uniform, selector and evidence-frame oracle on natural video, selectors recover about
    0-40 % of the oracle gain: the HERBench paper itself about 0 % (BLIP top-k, BOLT, AKS at or below uniform on
    three backbones; on TSO 17 % at best, oracle gain there +12 points); KFS-Bench on Qwen2.5-VL-7B at 64 frames
    6-21 % (Video-MME) and 16-20 % (LongVideoBench, oracle 81.6 against 60.0 uniform); ReKV 11-26 % on a 7B;
  - high recoveries only on synthetic haystacks (BOLT's concatenated videos 62 %) and tiny models;
  - typical gains over uniform +1 to +5 points; independent re-runs put several selectors at or below uniform;
  - nearly all selectors score frames one at a time; joint (diversity) selection adds 2-5 points at 8 frames; no
    selector found that reasons over relations between evidence frames and closes an oracle gap;
  - closest to our gate: ReKV (own attention keys), FlexSelect (attention at layer 20 of Qwen2.5-VL-7B), VideoITG
    variant C and the M-LLM selector (trained heads on fine-tuned models). No linear probe on the frozen answering
    model's states with evidence labels + re-read was found.
- **Reading:** the D1 gate's 47-57 % of the oracle gain on HERBench TSO is above what is published for natural
  video, with the caveats that it uses frame-level labels from the same benchmark and is one task. "Does not reach
  the oracle on natural video" is the state of the field, not a defect peculiar to this gate.

## 2026-12-13 17:55 — Visual Haystacks check returned: usable as a confirmation row; three papers of Oct-Nov 2026 are new closest prior art

- **Report:** `outputs/mechanism/dataset_screen/SEARCH_visual_haystacks_2026-12-13.md` (unverified against the
  PDFs by us; the three follow-up papers have not been read yet).
- **As a dataset:** single-needle is a dilution setting (7-8B models 81-88 % at N = 1 -> 53-58 % at N = 50; the
  needle alone restores about 0.89), data are small (COCO 2017, about 19 GB; annotations MIT). Catches: no train
  split (a gate needs its own training questions); negatives are not nested across N; files sorted by answer;
  position effects of 10-25 points; the ceiling is about 0.8-0.9; published in-model selection finds the needle
  on 0.83 of questions at N = 10 and less at larger N, so a gate would limit there; the multi-needle track is near
  chance on the needles alone.
- **Prior art that changes the picture (to be read in full before anything is claimed):**
  ReToken (arXiv 2607.28627, 2026-10: a learned relevance token on a frozen VLM, top-1 image, answers from its
  cache, with an oracle row); GAVR (arXiv 2611.40510, 2026-11-30: frozen, training-free select-verify-re-read,
  an accuracy decomposition coverage x verification x readout, and a stylized dilution model
  Delta_N = Delta_1 / (1 + (N - 1) rho)); "Heads That Write, Not Just Point" (arXiv 2611.04903, 2026-11-03: a
  needle-pointing attention head with causal ablations across N). These touch the mechanism claim itself (a
  1/N-type dilution law and causal tests on a frozen VLM), on images and single evidence. What they do not have,
  as far as the report goes: a law measured on attention mass, video, several evidence frames (k), the position
  control, the scale / fine-tuning slope results.
- **Proposed to Tal:** read the three papers in full and write a claim-by-claim comparison before any new
  experiment or dataset work.

## 2026-12-13 18:24 — prior-art comparison (Tal: "yes start the comparison, is our paper invalidated?"): not invalidated, contributions to be redrawn

- Three readers (subagents; papers read in full from local extractions checked against the arXiv HTML): GAVR
  (arXiv 2611.40510v1, 2026-11-30) and ReToken (2607.28627, v1 2026-07-30, "Accepted to NeurIPS 2026"); "Heads That
  Write, Not Just Point" (2611.04903v1, "Accepted to NeurIPS 2026") plus neighbours; a third reader is on Ge et
  al. (2606.16353, "NeurIPS 2026"), Li et al. (2611.24267) and Ghaffari et al. (2609.22101).
- **Document:** `docs/PRIOR_ART_VHS_SELECTION_2026-12-13.md` (untracked, for Tal; quotes are the readers', to be
  checked against the PDFs before use).
- **Verdict so far, by claim:**
  - Share law: the functional form cannot be claimed (for one evidence item it is softmax algebra with a constant
    logit gap; in print as theory or stylized model: Velickovic et al. 2024 Lemma 2.1, Ge et al. 2026 Prop. 2 for
    video in the Qwen2.5-VL-7B setting, GAVR Eq. 5 "a model, not a law", Ghaffari et al. 2026). Still ours as far as
    read: the measurement on attention mass against N on two frozen video-LLMs, the constancy of the preference in
    N, the k term, the fixed sink share, the failed three-group law.
  - Influence exponent and its prediction from the law: nothing found.
  - Gate + re-read: the idea and a plain / selector / oracle ladder exist for single-needle image haystacks
    (MIRAGE 2024, ReToken, GAVR). Ours: flat in N and within 0.011 of the oracle, several evidence frames, video,
    the position control.
  - Alternatives: "an in-model signal beats SigLIP" is published (ReToken Table 2, pointer heads Table 2); the 32B
    and the level-against-slope results are not.
  - Limits (count decay, natural-video oracle, exact-set curve): nothing found.
- **New questions for our own data:** (1) ReToken shows an encode-side effect (the evidence image's cached states
  degrade when encoded among distractors: 80.7 against 87.8 at C = 50): our plain-against-oracle gap mixes it with
  read-side dilution; (2) why the answer position and not the question's content token (pointer-heads Table 10);
  (3) do our L20 photographs on InternVL3.5-8B show their L20-21 heads.

## 2026-12-13 18:29 — prior-art comparison complete: the formula is standard, the measurement and the exponent are ours

- Third reader returned (Ge et al. 2606.16353 v2 read in full; Li et al. 2611.24267 v2 from its LaTeX source;
  Ghaffari et al. 2609.22101 v1). Added to `docs/PRIOR_ART_VHS_SELECTION_2026-12-13.md` (untracked, for Tal).
- Ge et al. (frozen Qwen2.5-VL-7B with trained memory modules, streaming video): Proposition 2 is the k = 1 share
  law as a lower bound, derived by softmax algebra; nothing measured inside the model; used as motivation. Li et
  al. (LoRA-tuned agent): an identity that gives the count-weighted form; nothing measured; its three-group
  partition implies a shrinking non-visual share, the opposite of our fixed sink fraction. Ghaffari et al. (text):
  an accuracy bound through the maximum distractor logit (a rival mechanism to mean dilution); internal
  measurement of standardised distractor scores at N = 20 / 50 / 100, never the evidence share; a BM25 gate with a
  re-read on GPT-4.1 (gated flat near 0.71 where raw falls 0.69 -> 0.595; +0.070 [0.000, +0.140] at fixed recall).
- **Final verdict on the share law:** functional form not claimable (cite Velickovic, Ge, Li, GAVR, Ghaffari);
  measured on attention mass against N on video models: ours; constancy of the preference in N: ours and the
  empirical content; the k algebra is not new, the measured k dependence is; the link to a causal exponent is
  entirely ours. Gate: precedents in text (Ghaffari), streaming video with trained modules (Ge, Li) and images
  (MIRAGE, ReToken, GAVR); not found: flat in N on a frozen video reader behind a probe on its own states, and
  alpha = 0 under the gate.
- **Bottom line told to Tal:** not invalidated; the claim is "we measure the standard dilution picture inside the
  model, tie it to a causal exponent, and show what changes the slope", not "a dilution law" or "a gate".
- Offered next: a half-page redrawn contribution list for Tal's professors. Nothing else started.

## 2026-12-13 19:45 — B1: third 8-epoch trainer ended, passes the rule; its two evaluations submitted (354938, 354939)

- Trainer 349460 (seed 2) COMPLETED after 3-07:36 h on n322, Restarts = 0. Validation accuracy per epoch (600 rows):
  0.698 / 0.698 / 0.732 / 0.732 / 0.792 / 0.733 / 0.762 / 0.768; best epoch 4 of 0..7 (0.792), train loss still
  falling (0.091 -> 0.034). The best epoch is not the last, on all three seeds (6, 5, 4): by the rule of
  2026-12-10 11:30 the 8-epoch adapters are not undertrained.
- Submitted (dry-runs read; same wrapper and flags as 354175-78): `sbatch/mechanism/b1_eval.sbatch`,
  `ADAPTER=outputs/mechanism/b1_lora/train_ep8/seed2/20261210_112709_paper_nofence_none/adapter`, a100-public /
  l40s-public, 12 h wall. **354938** `b1_ev8_s2` (NLIST = 8 16 32 64, 24h_4g) and **354939** `b1_ev8_s2_N128`
  (24h_1g) -> `outputs/mechanism/b1_lora/eval_ep8/seed2/seq_len_<N>_test/`. Both pending on Priority.
- Seeds 0 and 1 so far (1,200 rows per split; 354175 and 354178 COMPLETED, 354176 and 354177 running):
  seed 0 N = 8 / 16 / 32 / 64: 0.899 / 0.797 / 0.623 / 0.528; seed 1 N = 8 / 16 / 32 / 128: 0.858 / 0.796 / 0.673 /
  0.497. For scale, the 3-epoch mean of three seeds was 0.798 / 0.725 / 0.606 / 0.518 / 0.426. No verdict before
  all three seeds are in.
- Learning-curve jobs 354720 (GPU node, 2h_2g) and 354721 (cpu-amd) still pending (Priority / QOSGrpCpuLimit).

## 2026-12-13 21:15 — D1 learning curve landed (354720): the HERBench probe is not limited by the number of training videos

- The race: 354720 (GPU node n312 for its CPUs, 2h_2g) started 21:06 after 3 h 50 min pending and COMPLETED in
  6 min 33 s; 354721 (cpu-amd) cancelled by the watcher, never started. Output
  `outputs/mechanism/d1_herbench/probe_diag/data_limit1/DATA_LIMIT.md` (part A only; part B is in STATE 2026-12-13).
- **Held-out ranking AUC at N = 128 (frames of five folds pooled), linear probe at C = 0.0003, by share of each
  fold's training videos:**

  | training videos | TSO | FAM | AC |
  |---|---|---|---|
  | 6 | 0.938 | 0.758 | 0.834 |
  | 12 | 0.954 | 0.769 | 0.847 |
  | 25 | 0.952 | 0.787 | 0.858 |
  | 38 | 0.954 | 0.797 | 0.868 |
  | 50 | 0.955 | 0.799 | 0.866 |

  C = 0.003 gives the same shape, 0.002-0.009 lower at 50 videos.
- **Reading:** TSO is flat from 12 videos on. FAM and AC still rise, but the last doubling (25 -> 50 videos) adds
  +0.012 and +0.008 and the last step (38 -> 50) +0.002 and -0.002. Extrapolating the last doubling, another 50
  videos would add about 0.01: no amount of same-kind data brings FAM (0.80) or AC (0.87) near TSO, and TSO at
  0.955 already misses the exact set. With the earlier results (regularisation +0.04 to +0.11, MLP / relational
  heads +0.00) the three cheap levers on the probe (data, regularisation, head) are exhausted: what limits the
  HERBench gate is what the layer-20 end-of-frame state holds about "is this frame evidence", one frame at a time.
- Caveat: one seed of the video subsets per fold; differences under 0.005 are not resolved.
- Nothing submitted from this. Gate options that remain (sub-query gate, clip unit) need a mini-plan and Tal's word.

## 2026-12-13 22:35 — B1: 8-epoch test ladder complete for seeds 0 and 1; seed 2 evaluations pending

- 354175 / 354176 (seed 0) and 354177 / 354178 (seed 1) COMPLETED, exit 0 (6:09, 7:30, 8:42, 5:52 h). Run dirs
  `outputs/mechanism/b1_lora/eval_ep8/seed<s>/seq_len_<N>_test/<stamp>_faithful`. Plain LoRA, every frame, the
  paper's layout, 1,200 rows per split, 24 question types pooled:

  | | N = 8 | 16 | 32 | 64 | 128 |
  |---|---|---|---|---|---|
  | seed 0 (best epoch 6) | 0.899 | 0.797 | 0.623 | 0.528 | 0.482 |
  | seed 1 (best epoch 5) | 0.858 | 0.796 | 0.673 | 0.559 | 0.497 |
  | mean of the two | 0.878 | 0.796 | 0.648 | 0.544 | 0.490 |
  | 3-epoch adapters, mean of three seeds | 0.798 | 0.725 | 0.606 | 0.518 | 0.426 |

- Reading so far (two seeds, no verdict): five more epochs lift the level by +0.08 at N = 8 and +0.03 to +0.07
  at N >= 32; the fall from N = 8 to N = 128 is 0.39 (3 epochs: 0.37). The level moves, the fall does not shrink.
- Seed 2 evaluations 354938 / 354939 pending on Priority; every public GPU is in use and the scheduler's estimate
  is 2026-12-18 (an upper bound that moves as running jobs end early; the four evaluations above started within
  30 minutes on a full cluster). Left as submitted; a waiter reports when they end.

## 2026-12-14 10:55 — **B1 verdict (8-epoch adapters, three seeds): changes the claim. The LoRA lift does not collapse at N >= 32 (REPORT TO TAL)**

- 354938 (`b1_ev8_s2`, n307, 5:59 h) and 354939 (`b1_ev8_s2_N128`, n322, 6:41 h) COMPLETED, exit 0; started 04:32
  and 03:35 on 2026-12-14 (the scheduler's estimate had been 2026-12-18). Seed 2: 0.866 / 0.761 / 0.618 / 0.537 /
  0.463 at seq 8..128. All fifteen reads: 0 parse failures in 18,000 rows.
- Table per evidence regime: `outputs/mechanism/b1_lora/LADDER_8ep_vs_frozen.md` (written by the existing
  `b1_by_regime.py`; P / G / O = the stored frozen ladder on the same rows). Mean of three seeds:

  | regime (types) | reading | seq 8 | 16 | 32 | 64 | 128 |
  |---|---|---|---|---|---|---|
  | all 24 | LoRA, 8 epochs | 0.874 | 0.784 | 0.638 | 0.542 | 0.481 |
  | all 24 | LoRA, 3 epochs | 0.798 | 0.725 | 0.606 | 0.518 | 0.426 |
  | all 24 | frozen plain P | 0.515 | 0.415 | 0.348 | 0.285 | 0.220 |
  | all 24 | gated two-pass G | 0.562 | 0.547 | 0.481 | 0.447 | 0.372 |
  | all 24 | oracle two-pass O | 0.628 | 0.597 | 0.544 | 0.512 | 0.440 |
  | fixed k = 1 (7) | LoRA, 8 epochs | 0.932 | 0.887 | 0.790 | 0.703 | 0.635 |
  | fixed k = 1 (7) | P / G / O | 0.606 / 0.663 / 0.826 | 0.500 / 0.734 / 0.834 | 0.469 / 0.663 / 0.820 | 0.363 / 0.706 / 0.843 | 0.306 / 0.626 / 0.820 |
  | growing k (12) | LoRA, 8 epochs | 0.886 | 0.775 | 0.603 | 0.512 | 0.462 |
  | growing k (12) | P / G / O | 0.567 / 0.628 / 0.664 | 0.462 / 0.590 / 0.632 | 0.355 / 0.507 / 0.541 | 0.292 / 0.415 / 0.465 | 0.225 / 0.340 / 0.365 |
  | whole video (5) | LoRA, 8 epochs | 0.767 | 0.664 | 0.508 | 0.387 | 0.311 |
  | whole video (5) | P (= G = O) | 0.264 | 0.184 | 0.164 | 0.160 | 0.088 |

  Seed spread of the all-24 row at most 0.055; row-level 95 % intervals of one seed about +-0.03.
- **Verdict against the brief.** Band: "LoRA lifts N <= 16 and collapses at N >= 32". Changes the claim if: "LoRA
  holds at N >= 32 -> the paper needs a training-alternative section". Landing: **changes the claim.** LoRA - P is
  +0.36 / +0.37 / +0.29 / +0.26 / +0.26; the lift at seq 128 is 0.7 of the lift at seq 8 and is above the gate at
  every length in the all-types row (+0.31 -> +0.11) and above the oracle read too (the frozen reader's level on
  the kept set is the ceiling of G and O, and training moves that level). The adapters are not undertrained by
  the rule of 2026-12-10 11:30 (best validation epoch 6, 5, 4 of 0..7). The 3-epoch ladder gave the same landing
  on 2026-12-11; five more epochs add +0.08 at seq 8 and +0.02 to +0.06 at seq 32..128.
- **What does not change.** (1) The fall with N stays: 0.39 from seq 8 to 128 over all types (3 epochs 0.37; frozen
  plain 0.30; gate 0.19; oracle 0.19). On the seven fixed-k types, where the oracle read is flat (0.826 -> 0.820),
  LoRA falls 0.932 -> 0.635: 0.30, the frozen model's own fall (0.606 -> 0.306), and from seq 64 the frozen gate
  equals the trained reader (0.706 / 0.626 against 0.703 / 0.635) without any training. Training on short videos
  shifts the level; it does not shift the slope. (2) Answers above 16 (unseen in training): 1 right of 318.
  (3) E1 (3-epoch adapters, 19 gateable types): the same LoRA reader behind the gate is above itself on every
  frame from seq 16 (0.642 against 0.467 at seq 128): the two are complementary, not rivals.
- **Not run:** the 8-epoch adapters behind the gate (E1 used the 3-epoch ones); a LoRA trained with long videos
  (outside the protocol: train <= 16).
- Nothing further is submitted. The queue is empty. Closing summary follows.

## 2026-12-14 11:10 — CLOSING SUMMARY of the campaign (Part A restructure + Part B mechanism cells)

### What ran

- **Part A**, steps R1-R15, each with its proof in `outputs/restructure/STATE.md`. R15 (docs, commit `dca2d6f`)
  waits for Tal's review. Branch `restructure-2026-12`; nothing merged to `master`, nothing pushed by force.
- **Part B**, the ten cells of the brief (S0, M1-M4, B1-B3, C1-C2), all with a verdict in the table at the top of
  this file, and five extensions Tal asked for after 2026-12-11: E1 (other readers behind the kept sets), E2
  (first / last rule; analysis only by Tal's decision), the count-axis tables, the dataset screen, D1 (HERBench
  with its probe diagnostics), and a prior-art comparison (six papers read in full).
- 95 jobs in `outputs/mechanism/jobs.tsv`: 77 completed, 12 cancelled by us, 5 failed, 1 timeout; about 550
  GPU-hours, of which about 220 are the three 8-epoch trainers. Index of canonical runs: `INDEX.md`.
- Rules kept: no edit under `legacy/`, no write into an existing run dir, no `RESULTS.md` entry, no pip install,
  no artifact edit, no csv column or run-dir tag renamed. Two documents wait untracked for Tal:
  `docs/RESULTS_DRAFT_2026-12-12.md`, `docs/PRIOR_ART_VHS_SELECTION_2026-12-13.md`.

### What each cell found

| cell | question | landing | finding |
|---|---|---|---|
| S0 | does every instrument run | green | all smokes green before their cells |
| M1 | is the share law general on MMReD | in band | every type with fillers follows the k/N form (e^s 1.79 needle, 0.99-1.18 counting); gated filler mass 0 at every N |
| M2 | is it a Qwen artefact | **changed the claim** (reworded, Tal 2026-12-10) | the form holds on InternVL3.5-8B; the preference constant is backbone- and dataset-specific (VNBench e^s at most 1.33 over 36 modules against 1.94) |
| M3 | is the causal test general on MMReD | **changed the claim** (reworded, Tal 2026-12-09) | influence falls with N on every type (plain alpha 0.45-0.99); the gate removes the N dependence (needle alpha 0.02); a decay in the count remains under the gate; counting flips are weak edits (1.0-1.6 times a control) |
| M4 | does it hold beyond MMReD | in band | VNBench: plain alpha positive on Qwen (9 of 9 intervals) and InternVL (8 of 9); gated within 0.08 of 0 |
| B1 | does fine-tuning fix it | **changes the claim** (2026-12-14) | the LoRA lift holds at long N (+0.26 at seq 128, above G); the fall with N stays (0.30 on fixed-k types, the frozen model's own) |
| B2 | can an outside selector replace the gate | in band | SigLIP top-k below G on both datasets (VNBench N = 64 0.69-0.73 against 0.868) |
| B3 | does scale fix it | in band | the 32B falls too (VNBench 0.864 -> 0.758; MMReD 0.665 -> 0.344); it removes about 40 % of the 7B's drop on VNBench |
| C1 | headline rows with intervals | in band | G - P +0.151 / +0.192 (VNBench N = 64 / 128), +0.045 / +0.162 (MMReD seq 8 / 64); every interval excludes 0 |
| C2 | position or share | in band | kept frames at far positions keep the gain (far - P +0.151 of O - P +0.161 on VNBench): the loss is share, not distance |
| E1 | other readers behind the gate | no band | 32B +0.03-0.10 over the 7B; LoRA behind the gate above LoRA on every frame from seq 16 |
| E2 | selection rules | no band; analysis only | first / last rule lifts trigger types to 0.98 on oracle sets, 0.81-0.90 on gate sets |
| count axis | accuracy against the count | analysis | VNBench gated 0.85-0.94 for k = 1-4, 0.62-0.65 for k = 5-6 at every N; MMReD counts above 16 right on 2 of 530 rows |
| D1 | natural video (HERBench) | pass rule missed at N = 128 | oracle read flat in N (TSO 0.69-0.70 while plain falls 0.56 -> 0.31); the probe gate recovers about half on TSO, hurts AC and FAM at short N; regularisation, a richer head and more videos do not close it; TSO needs the exact evidence set |

### What changes for the paper's four contributions

The brief names no list; the four below are the ledger of 2026-09-14 (the law / the knockout / localization / the
residual wall) as the December brief reads them (share law; causal test; decomposition with the gate as the
instrument; what does not fix it and what remains).

1. **The share law.** Stronger in breadth, narrower in wording. Breadth: every MMReD type with fillers, two
   backbones, VNBench. Wording, twice: the preference constant is specific to backbone and dataset (M2), and the
   formula itself is in print in at least five places (prior-art comparison, 2026-12-13). What is claimed is the
   measurement on attention mass against N, the constancy of the preference in N, the measured dependence on the
   number of evidence frames, and the link to the exponent below.
2. **The causal test (influence exponent).** Holds on every type and on VNBench on both backbones; the gate sends
   it to about 0. Reworded (M3): the counting exponent is not the needle's, and under the gate a decay in the
   count remains, so "the gate removes the dependence on N", not "the gate removes the decay". The counting flips
   are weak edits and are reported with that caveat. No prior paper found with an influence exponent.
3. **The decomposition, with the gate as the instrument.** The headline rows now have intervals that exclude 0
   (C1), the position control shows the loss is share and not distance (C2), and an outside selector does not
   replace the model's own state (B2). Limits to state: "select, then re-read" is not new as an idea; on natural
   video the oracle row carries the mechanism (flat in N on HERBench TSO) while the simple probe recovers about
   half of it on one task and fails on two; counting tasks behind an oracle leak the answer through the number of
   frames shown (AC) and cannot be mechanism evidence. The gate stays an instrument; no method claim on natural
   video.
4. **What does not fix it, and what remains.** Scale: unchanged claim (B3). **Fine-tuning: the claim changes
   (B1).** "Fine-tuning does not fix it" is false as a statement about accuracy: a LoRA trained on short videos is
   above the frozen gate at every length. What survives is a statement about the slope: training shifts the level
   and leaves the fall (0.30 on fixed-k types, equal to the frozen model's), a gate removes the fall and leaves
   the level, and the two add (E1). By the brief this needs a training-alternative section; the paper's main
   table needs the LoRA row beside G, and the sentence "nothing is trained but the probe" becomes a property of
   the instrument, not an argument that training is useless. The residual wall is confirmed and sharpened: counts
   above 16 are right on 2 of 530 rows (MMReD, every reader), and on VNBench the decay under the gate starts at
   k = 5.

### Open, and whose move it is

- **Tal:** how the paper states the fine-tuning result (the section above is a proposal, not a decision);
  whether to run the 8-epoch adapters behind the gate (about 20 GPU-h, the E1 route; the natural row for a
  training-alternative section); the redrawn contribution list for the professors; `docs/RESULTS_DRAFT_2026-12-12.md`
  against `RESULTS.md`; gate work on HERBench (stop, sub-query gate, or clip unit: each needs a mini-plan);
  Visual Haystacks and LongVideoBench (space on `/rg`); two more fold seeds for the HERBench gate rows; the two
  rival accounts raised by the prior art (maximum distractor; encode side against read side); R15 review.
- **Nothing is queued or running.** Number freeze about 2027-01-03.

## 2026-12-14 12:10 — meeting preparation opened (Tal: professors' meeting on 2026-12-16 to decide the paper's direction)

- Tal's request: a sweep of the results that matter, candidate contributions checked against the literature, the open
  dilemmas (mechanism paper with the simple gate, or a stronger gate as the method; what to say about prior work;
  whether aggregation stays the focus; which datasets), simple figures, and later an artifact for his peers.
- First draft of five figures from stored tables (no job): `outputs/mechanism/meeting_2026-12-16/meeting_figs.py`
  -> `outputs/mechanism/meeting_2026-12-16/figs/fig1_fall_and_selection.png` (plain / gate / oracle on VNBench,
  MMReD one-evidence types, HERBench TSO), `fig2_share_law.png`, `fig3_influence.png`, `fig4_level_and_slope.png`
  (32B; LoRA), `fig5_count.png`. Sources are named beside each block of numbers in the script.
- Positions put to Tal in chat (his to accept or change): mechanism paper with the gate as the instrument; the
  focus is dilution of evidence with length, with aggregation as the k axis and the residual count limit.
  Nothing else started; no job queued.

## 2026-12-14 13:00 — meeting figures, second draft after Tal's questions; 7B against 32B split by task family

- Tal's questions on the first draft: how frames are sampled, what "every frame" and the "gated" influence line
  are, whether the 32B's fall is visible, how tasks should be separated, the preference constant.
- New number (stored runs, no job): the B3 runs split by task family on the shared rows (150 per family and N).
  Retrieval: 7B 0.967 / 0.960 / 0.953 / 0.947 / 0.920, 32B 0.967 / 0.980 / 0.967 / 0.967 / 0.967. Ordering: 7B
  0.920 / 0.947 / 0.893 / 0.840 / 0.673, 32B 0.907 / 0.913 / 0.873 / 0.853 / 0.793. Counting: 7B 0.620 / 0.507 /
  0.460 / 0.413 / 0.387, 32B 0.720 / 0.667 / 0.600 / 0.613 / 0.513. Ordering + counting without `cnt_edit2` (at
  0.2 under every reading), 250 rows: 7B 0.860 -> 0.596, 32B 0.900 -> 0.736. Row sets differ between N (planted
  protocol skips rows), as in `b3/SCALE_vnbench.md`.
- Figures redrawn: series renamed ("standard read: all N frames"; "other frames masked" for the influence
  figure, which is the one-forward oracle-masked arm of `probe_hahn`, not the two-pass re-read); fig4 left panel
  now shows the ordering + counting rows.

## 2026-12-14 13:40 — meeting preparation: correction on the temperature test; artifact plan put to Tal (not written)

- **Correction of what was told to Tal at 13:00:** attention sharpening WAS tested on the official MMReD data, not
  only on the retired custom data: DIAG cell D3 (`outputs/diag/STATE.md`, 2026-09-22 17:35 and 2026-09-23 00:20;
  jobs 156700, 156776; frozen 7B, question-first layout, temperature on decoder modules >= 12, 50 official rows
  per type). Needle exact match at N = 32: 0.60 base, 0.54 / 0.44 / 0.34 / 0.22 at tau 1.5 / 2 / 3 / 4; at N = 128:
  0.24, 0.26 / 0.24 / 0.14 / 0.10. The needle's relative edge rises (x2.7 -> x3.5) while the freed mass goes to the
  prompt / sink tokens and the needle's absolute mass falls. log-N scaling: no effect. Caveats for the paper: the
  question-first layout, 50 rows, code now under `legacy/v2`.
- Answers given: figure 3 is `char_at_frame` (one evidence frame at every N), which is why the masked line is flat;
  on counting types the masked exponent is 0.58-0.66 because the count grows with N (-0.04 / -0.07 in N with the
  count held, `m3/ALPHA_N8-128_gated.md`).
- Estimates given (mine, not measured): Visual Haystacks about 5 working days and 40-60 GPU-h to a table.
- Artifact: outline proposed in chat; Tal: "dont write it yet". Nothing built.

### 2026-12-14 15:30 — literature numbers: check against the papers (Tal: "can you just check them?")

- Before: the numbers in `dataset_screen/SEARCH_*.md` and `docs/PRIOR_ART_VHS_SELECTION_2026-12-13.md` were read
  through page-summary tools and carry "check against the PDF" notes. Two reading subagents now check them against
  the arXiv HTML / PDF text directly (downloads in the session scratchpad; no job, no GPU). Known conflict to
  settle: Qwen2.5-VL-7B on LongVideoBench at 64 frames is 60.0 in one file and 59.5 in the other.
- Housekeeping: the trainer watcher shell (jobs 349460, 350146, 350147, all ended) was stopped.
- After (16:00): both readers finished. **No table cell, derived share, quote or equation form in the checked
  files is wrong.** Reports: `dataset_screen/LITCHECK_natural_video_2026-12-14.md`,
  `dataset_screen/LITCHECK_visual_haystacks_and_gains_2026-12-14.md`; a dated correction note was added at the top
  of the three `SEARCH_*` files and of `docs/PRIOR_ART_VHS_SELECTION_2026-12-13.md` (bodies left as returned).
- What was wrong was the setting attached to two KFS-Bench numbers: (1) 59.5 / 64.0 (uniform, Qwen2.5-VL-7B, 64
  frames) are on the full sets and 81.6 / 72.5 on the labelled subsets; the matched pairs are 60.0 -> 81.6
  (LongVideoBench subset) and 63.1 -> 72.5 (Video-MME subset), both baselines being weighted means of the paper's
  Table 7; (2) the paper states no frame count for the 81.6 / 72.5 cells and does not call them an oracle.
- Not usable as a selector-against-oracle row: BOLT (its 56.85 is uniform sampling on the right video). Unmatched
  frame budgets: ReKV, LSDBench. HERBench task cells are 100 questions (TSO BLIP gain = 2 questions).
- Reworded for quoting: GAVR head (21, 10) holds for 4B / 8B only; GAVR's N = 10 ladder was from its replication
  runs (main tables 0.654 / 0.678, 0.787 / 0.800, 0.834 / 0.866); pointer heads are in layers 20, 21, 23; ReToken's
  LVBench 40.6 -> 48.6 is a cached-100-frames setting (raw 2 FPS 58.0); MIRAGE's 12 layers and top-1 / top-3 are
  from its code; three Visual Haystacks items are read off figures.
- Not checked: venues of CG-Bench / CG-AV-Counting / LongVideoBench, counts taken from annotation files, dataset
  sizes and licences (none are in the papers); Ge et al. Fig. 3; all papers but KFS-Bench against HTML only (no PDF
  tool on this machine). Subagents could not write report files; the two LITCHECK files are my transcription of
  their returned tables.

### 2026-12-14 16:20 — meeting artifact: build started (Tal: "can you go ahead and create the artifact?")

- Before: one scrolling page for the 2026-12-16 meeting, nine sections as proposed at 13:40 (setup, the problem
  with the three task levels, mechanism, test, regular fixes, what remains, where we stand, decisions, appendix).
  Defaults taken as proposed (Tal gave no changes): my recommendations shown under each decision, marked as
  proposals; literature numbers only from the 2026-12-14 check; about 15 minutes of presenting. Every number comes
  from a stored table; source file kept under `outputs/mechanism/meeting_2026-12-16/`. No job, no GPU.
- After (17:10): published, version 1: https://claude.ai/artifact/DcYqshiXwzetd7j5eYgThq (private to Tal until he
  shares it). Source: `outputs/mechanism/meeting_2026-12-16/meeting_brief.html` (untracked prototype; republishing
  the same path keeps the link). Nine sections as planned; the three task levels are a switch in section 2; the
  literature section carries the selector-against-ideal-selection strip with the checked numbers and its caveats;
  section 8 holds five decisions, each with a marked proposal.
- Checks done: the page's script passes a syntax check. **The rendered page was not looked at** (no preview tool
  in this session): layout, label collisions and the dark theme are unverified until Tal opens it.
- Numbers added beyond the five figures, each from a stored table: VNBench by needles and per task
  (`TWOPASS.md`), MMReD per type and by regime (`LADDER.md`, `LADDER_8ep_vs_frozen.md`), HERBench AC / FAM
  (`D1_TABLES.md`), decomposition and positions at N = 64 (`c1/DECOMPOSITION.md`, `c2/POSITIONS_vnbench_N64.md`),
  uniform sampling (`TWOPASS_UNIFORM.md`, from the 13:00 entry), temperature (DIAG D3).
- Per the standing rule, no further edit or republish of the artifact without Tal's word.

## 2026-12-14 18:30 — E1 repeated with the 8-epoch adapters (Tal: "i wnat to run the 8 epcoh adapters on the gated version") — before

- **What:** the three 8-epoch plain-LoRA adapters of B1 (best validation epoch, `b1_lora/train_ep8/seed{0,1,2}/
  <stamp>_paper_nofence_none/adapter`) re-read the stored kept sets of E1 / E2 (`e2_rules/kept/{Or,Gr,O19,G19}/
  seq_len_<N>.csv`, N = 8..128, 19 gateable types): the same wrapper, flags and families as jobs 351701-03, only the
  adapter and the output root change. No training, no new code. Output root `outputs/mechanism/e1_readers/lora_8ep/
  seed<s>/<family>/seq_len_<N>_test/` (new folder beside `lora_3ep`; no stored run dir is touched).
- **Question:** does selection remove the fall with N for the fully trained reader too (3-epoch adapters, positional
  types: every frame 0.873 -> 0.569, oracle sets 0.924 -> 0.933)? Extension cell, no band.
- **Cost:** 351701-03 took 7:45-8:30 h each on an A100 for the same 20 cells, so about 25 GPU-h in all.
- **Preflight 18:21:** every GPU on every partition in use (jobs will pend); 24h_1g 4 free slots, 3 used here.
- **Dry-run read (seed 0, STAGE=0):** `python -u legacy/v2/experiments/evaluate.py --dataset mmred --data-root
  data/mmred_hf --config seq_len_<N> --split test --adapter <8-epoch adapter> --arm plain --two-pass --kept-from
  outputs/mechanism/e2_rules/kept/<family>/seq_len_<N>.csv --output outputs/mechanism/e1_readers/lora_8ep/seed0/
  <family>/seq_len_<N>_test`; DRY_RUN not set in the shell.
- **Submitted 18:32:** `sbatch -p l40s-public,a100-public --qos=24h_1g --time=12:00:00 --export=ALL,SEED=<s>,
  ADAPTER=<adapter>,OUTPUT_ROOT=outputs/mechanism/e1_readers/lora_8ep/seed<s> sbatch/mechanism/e1_lora_reread.sbatch`

  | job | seed | adapter run dir | output root | log |
  |---|---|---|---|---|
  | 357953 `e1_lora8_s0` | 0 | `b1_lora/train_ep8/seed0/20261210_150955_paper_nofence_none` | `e1_readers/lora_8ep/seed0/` | `logs/e1_lora8_s0-357953.out` |
  | 357954 `e1_lora8_s1` | 1 | `b1_lora/train_ep8/seed1/20261210_151152_paper_nofence_none` | `e1_readers/lora_8ep/seed1/` | `logs/e1_lora8_s1-357954.out` |
  | 357955 `e1_lora8_s2` | 2 | `b1_lora/train_ep8/seed2/20261210_112709_paper_nofence_none` | `e1_readers/lora_8ep/seed2/` | `logs/e1_lora8_s2-357955.out` |

  All three PENDING (Priority) at 18:32. Not yet verified: the executed command line is checked when the first log
  appears. Verdict: pending.

## 2026-12-14 19:20 — E3 (a LoRA reader trained on evidence-only inputs): mini-plan proposed, NOTHING written or run

- **Tal (19:05):** "write the mini plan for the packed trainer, lets do 4 epochs one seed for now." Earlier the same
  evening: "dont start yet".
- **Read for the plan (no file changed):** `legacy/v2/experiments/train.py` (267 lines; `--gate oracle` is the
  fenced one-forward read with every frame in the sequence, so it saves no time; the plain path is the one B1 ran),
  `legacy/v2/experiments/evaluate.py` (`kept_sample`, `encode_read`, `two_pass_read`: the packed read is the official
  prompt built from the kept frames only, layout `paper`, `model.generate`), `legacy/v2/core/mmred.py::evidence_frames`
  (whole-video types return every frame; an empty set is a valid label), `sbatch/mechanism/b1_train.sbatch`.
- **Frame counts** (stored oracle sets, test rows, `e2_rules/kept/O19`): mean kept frames 2.54 of 8 and 4.03 of 16
  over the 19 gateable types; with the five whole-video types 3.67 and 6.52, so 5.1 frames per training row against
  12 for the every-frame trainer.
- **Proposed (waiting for Tal's OK):** cell `e3_packed_lora`. A prototype script under `outputs/mechanism/
  e3_packed_lora/` runs the unchanged legacy trainer (plain path, B1 recipe, seed 0, the same 4,800 train rows,
  4 epochs) with one replacement: a row's frames are its evidence frames only. CPU checks first (prompt token ids
  equal the evaluator's packed read; `evidence_frames` equals the stored oracle sets), then a GPU smoke, then the
  run, then the read behind oracle and gate sets with `e1_lora_reread.sbatch`. Estimated 25 GPU-h in all (estimate
  from frame counts; the smoke gives the measured time per row). Nothing in `core/`, `experiments/` or `legacy/`.
- Queue: 357953-55 (E1 with the 8-epoch adapters) still pending at 19:15.

## 2026-12-14 19:50 — E3: Tal's OK ("ok go aead write ecerything you need and launch the checks and the packed gate trainers") — before

- **Scope OK'd:** the three files of the mini-plan, the CPU checks, the GPU smoke, then the run: ONE seed (0),
  4 epochs (Tal 19:05). MMReD only (the one dataset with a train split; the trainer is MMReD-specific).
- **To write:** `outputs/mechanism/e3_packed_lora/train_packed.py` and `check_packed.py` (prototypes, untracked),
  `sbatch/mechanism/e3_train_packed.sbatch` (left uncommitted for Tal's diff review). Nothing in `core/`,
  `experiments/`, `legacy/`.
- **Order:** CPU checks (labels = stored oracle sets; trainer prompt = evaluator's packed read, token for token;
  frames per train row) -> train smoke (`2h_2g`, 80 rows, 1 epoch) -> eval smoke (the smoke adapter through
  `e1_lora_reread.sbatch`, `FAMILIES=O19 NLIST=8`, into `outputs/_scratch/`) -> the 4-epoch run (`4d_1g`,
  `l40s-public,a100-public`, `--time=36:00:00`). Stop rule: a smoke that fails twice is reported, not retried.

## 2026-12-14 20:15 — E3: files written, CPU checks GREEN, train smoke submitted

- **Written:** `outputs/mechanism/e3_packed_lora/train_packed.py` (loads `legacy/v2/experiments/train.py` as a module,
  replaces its `frames` with "evidence frames only", refuses any call off the plain path, writes `packed.json` in
  the output root), `outputs/mechanism/e3_packed_lora/check_packed.py`, `sbatch/mechanism/e3_train_packed.sbatch`
  (uncommitted, for Tal's review).
- **CPU checks** (`python outputs/mechanism/e3_packed_lora/check_packed.py --limit 2400 --seed 0`, login node, the
  processor only, about 2 minutes): **label mismatches 0, token failures 0.**
  - labels: `evidence_frames` = the stored oracle sets on all 4,750 test rows the kept files name (950 per length,
    N = 8..128); on the 1,250 rows of the five types the files do not name, the evidence is every frame.
  - tokens: 52 test rows (one per type at seq 8 and 16, plus two text-only rows per length): the trainer's prompt has
    the same token ids and pixel values as `evaluate.py::encode_read(kept_sample(...))`, and the prompt-with-answer
    starts with the prompt.
  - rows the run trains on (4,800, seed 0): 5.33 frames per row packed against 12.00 (ratio 0.44); 113 rows have no
    evidence frame (text only: `steps_in_room` 78, `crowd_count` 20, `last_at_room` 9, `first_at_room` 6).
- **Job 357994** `e3_train_smoke`: `sbatch -p l40s-public,a100-public,l40s-shared,rtx6k-shared --exclude=n317
  --qos=2h_2g --time=01:30:00 --export=ALL,LIMIT=40,EPOCHS=1,VAL_LIMIT=20,OUTPUT=outputs/_scratch/e3_train_smoke
  sbatch/mechanism/e3_train_packed.sbatch`; dry-run read: `python -u outputs/mechanism/e3_packed_lora/train_packed.py
  --data-root <staged> --configs seq_len_8 seq_len_16 --no-fence --layout paper --gate none --seed 0 --epochs 1
  --limit 40 --val-limit 20 --output outputs/_scratch/e3_train_smoke`. Run dir `outputs/_scratch/e3_train_smoke/
  <stamp>_paper_nofence_none`, log `logs/e3_train_smoke-357994.out`. Pass: skips 0, loss finite, val above the
  majority answer or equal on 20 rows, adapter saved. Verdict: pending (every GPU busy at 20:10).

## 2026-12-14 19:31 (clock time) — queue: every shared GPU in use; E1 re-reads moved to a higher-priority QOS

- **Correction of today's timestamps:** the headings "19:20", "19:50" and "20:15" above were estimated and ran ahead
  of the clock; the real time of this entry is 19:31 (`date`). The order of the entries is right.
- **Why the jobs pend (Tal asked):** reason `Priority` on all of them. All 104 GPUs of a100-public, l40s, rtx6k, h200
  and b200 are allocated; over 200 jobs of other users are pending. Nothing is wrong with the jobs. The scheduler's
  estimated starts at 19:30: smoke 357994 on 2026-12-15 11:10; the three re-reads on 2026-12-16 12:40-13:00 (worst
  case: estimates assume every running job uses its full time limit).
- **QOS priority weights** (`sacctmgr show qos`): 2h_2g 84, 12h_4g 54, 24h_1g 20, 24h_4g 18, 72h_8g 10, 4d_1g 3.
  The re-reads sat on 24h_1g (job priority 148,477; the smoke on 2h_2g has 183,772). The 4-epoch trainer planned on
  4d_1g would have the lowest weight of all: it goes on 24h_1g instead if its measured time fits 24 h.
- **Done:** 357953-55 cancelled (never started) and resubmitted on 12h_4g (3 free slots), `--time=10:00:00`,
  `-p l40s-public,a100-public,l40s-shared,rtx6k-shared --exclude=n317` (the wrapper skips finished cells, so a
  preemption on an owner node costs one cell): **358021 / 358022 / 358023** `e1_lora8_s{0,1,2}`, same adapters,
  `--export` and output roots as before; job priority 164,813. Verdict: pending.
- **Found, not used:** partition `debug` (n305, 8 A100, 7 free at 19:30; QOS `debug`: 1 GPU per job, 1 running job
  per user, 2 h; in our association's QOS list). Nothing from this repo has run there: asked Tal before using it for
  the smoke.

## 2026-12-14 19:33 — E3 train smoke moved to the debug partition (Tal: "yes move the smoke to debug")

- 357994 cancelled (never started). **Job 358024** `e3_train_smoke`: `sbatch -p debug --qos=debug --time=01:30:00
  --export=ALL,LIMIT=40,EPOCHS=1,VAL_LIMIT=20,OUTPUT=outputs/_scratch/e3_train_smoke
  sbatch/mechanism/e3_train_packed.sbatch` (same wrapper and export as 357994; node n305, A100). First job of this
  repo on `debug`. Log `logs/e3_train_smoke-358024.out`. Verdict: pending.
- 358024 started at once on n305; `verify_submit.sh` PASS (executed command: `python -u
  outputs/mechanism/e3_packed_lora/train_packed.py --data-root <staged> --configs seq_len_8 seq_len_16 --no-fence
  --layout paper --gate none --seed 0 --epochs 1 --limit 40 --val-limit 20 --output outputs/_scratch/e3_train_smoke`;
  no DRY_RUN). Verdict: running.

## 2026-12-14 19:47 — E3 train smoke GREEN (358024); eval smoke and the 4-epoch run submitted

- **358024 `e3_train_smoke`: COMPLETED, 00:09:18, n305 (A100), exit 0.** Run dir
  `outputs/_scratch/e3_train_smoke/20261214_193417_paper_nofence_none/`: 80 train rows + 20 val rows, one epoch in
  310 s, train_loss 0.213, val_acc 0.350 (majority 0.050), skips 0, adapter saved; `packed.json` in the output root.
  The every-frame smoke of B1 (344030, same row counts, L40S) took 629 s: ratio 0.49, close to the frame ratio 0.44.
- **Time estimate from it:** every-frame epochs took 8.75 h (A100) to 10 h (L40S) for 4,800 train + 600 val rows, so a
  packed epoch is about 4.3-4.9 h and 4 epochs about 17-20 h. It fits 24 h, so the run goes on 24h_1g (QOS weight 20)
  and not on 4d_1g (weight 3). A walltime kill keeps the best adapter saved so far.
- **Job 358041** `e3_eval_smoke` (debug, 01:00:00): `sbatch/mechanism/e1_lora_reread.sbatch` with the smoke adapter,
  `FAMILIES=O19 NLIST=8`, output root `outputs/_scratch/e3_eval_smoke`; dry-run read: `python -u
  legacy/v2/experiments/evaluate.py --dataset mmred --config seq_len_8 --split test --adapter <smoke adapter> --arm
  plain --two-pass --kept-from outputs/mechanism/e2_rules/kept/O19/seq_len_8.csv`. Pass: a finished run with
  parse_fail 0. Verdict: pending.
- **Job 358042** `e3_train_s0`: `sbatch -p l40s-public,a100-public --qos=24h_1g --time=24:00:00
  --export=ALL,SEED=0,LIMIT=2400,EPOCHS=4,VAL_LIMIT=600 sbatch/mechanism/e3_train_packed.sbatch`; dry-run read:
  `python -u outputs/mechanism/e3_packed_lora/train_packed.py --data-root <staged> --configs seq_len_8 seq_len_16
  --no-fence --layout paper --gate none --seed 0 --epochs 4 --limit 2400 --val-limit 600 --output
  outputs/mechanism/e3_packed_lora/train_ep4/seed0`. Run dir `outputs/mechanism/e3_packed_lora/train_ep4/seed0/
  <stamp>_paper_nofence_none`, log `logs/e3_train_s0-358042.out`. Submitted before the eval smoke lands so it ages
  in the queue; it is cancelled if the eval smoke fails. Verdict: pending.
- E1 re-reads: 358021-23 on 12h_4g, two running and one pending at 19:47.

## 2026-12-14 19:49 — started and verified: E1 re-reads 358021 / 358022 (n321), E3 eval smoke 358041 (n305)

- `verify_submit.sh` PASS on 358021 (8-epoch adapter of seed 0, `--two-pass --kept-from e2_rules/kept/<family>`,
  output root `e1_readers/lora_8ep/seed0/`) and on 358041 (smoke adapter, `O19/seq_len_8.csv`,
  `outputs/_scratch/e3_eval_smoke`). 358021 / 358022 run on n321 (owner node: a preemption costs one cell, the
  wrapper skips finished cells). 358023 and the trainer 358042 pending (Priority).

## 2026-12-14 20:14 — E3 eval smoke GREEN (358041); a shortcut on the counting types, reported to Tal

- **358041 `e3_eval_smoke`: COMPLETED, 00:23:21, n305, exit 0, cells failed 0.** Run dir
  `outputs/_scratch/e3_eval_smoke/O19/seq_len_8_test/20261214_194833_faithful_twopass_kept-from`: the evaluator
  loads the packed-trained adapter and reads the stored oracle sets (950 rows, exact set 950 / 950, kept 2.54 blocks).
  The smoke adapter (80 train rows, one epoch; NOT a result) reads 0.786 on the 19 gateable types at seq 8.
- **Shortcut seen in it:** on `steps_in_room` (49 / 50) and `crowd_count` (36 / 50) the prediction equals the number
  of frames shown on every correct row. With a perfect-selection set the gold count IS the size of the kept set on
  these types, so a reader trained on such sets can answer by counting the images, without reading them (the
  "content-blind block counter" of the SOFTGATE verdict, 2026-09-21). Consequences: accuracy on dense counting types
  behind oracle sets will measure "counts the images shown", and behind the fitted gate every false or missed frame
  moves the answer by one. The gate-set rows and the non-counting types are the informative ones.
- The 4-epoch run 358042 stays queued (pending, Priority). E1 re-reads: 358021 / 358022 running on n321, 358023
  pending.

## 2026-12-15 11:21 — E1 re-reads with the 8-epoch adapters: seeds 0 / 1 done, seed 2 timed out one cell short; E3 trainer running

- **358021 `e1_lora8_s0`: COMPLETED, 06:54:08, n321, exit 0, 20 / 20 cells, cells failed 0.**
- **358022 `e1_lora8_s1`: COMPLETED, 07:27:37, n321, exit 0, 20 / 20 cells, cells failed 0.**
- **358023 `e1_lora8_s2`: TIMEOUT at 10:00:27 on n308 (A100, slower: the O19 N = 128 cell took 89 min against 60-67 min
  on the L40S), 19 / 20 cells.** Missing: `G19 / seq_len_128_test` (started 10:21, killed 11:09; its unfinished dir
  `20261215_102121_faithful_twopass_kept-from` holds only config.json and is left as it is; readers of the tree take
  the newest dir with report.txt). Not a smoke and not a "changes the claim" cell: resubmitted for that one cell.
- **Resubmission (before):** `sbatch -p l40s-public,a100-public,l40s-shared,rtx6k-shared --exclude=n317 --qos=12h_4g
  --time=03:00:00 --job-name=e1_lora8_s2b --export=ALL,ADAPTER=<8-epoch adapter of seed 2>,SEED=2,FAMILIES=G19,
  NLIST=128,OUTPUT_ROOT=outputs/mechanism/e1_readers/lora_8ep/seed2 sbatch/mechanism/e1_lora_reread.sbatch` (no comma
  inside a value). Preflight: 12h_4g FREE 3; every GPU busy at 11:20. Dry-run read: `python -u
  legacy/v2/experiments/evaluate.py --dataset mmred --config seq_len_128 --split test --adapter
  outputs/mechanism/b1_lora/train_ep8/seed2/20261210_112709_paper_nofence_none/adapter --arm plain --two-pass
  --kept-from outputs/mechanism/e2_rules/kept/G19/seq_len_128.csv --output
  outputs/mechanism/e1_readers/lora_8ep/seed2/G19/seq_len_128_test`. Expected about 1.5 GPU-hours.
- **358042 `e3_train_s0`: RUNNING on n311 (A100) since 2026-12-15 01:20; `verify_submit.sh` PASS** (train_packed.py,
  `--no-fence --layout paper --gate none`, `--epochs 4`, `--limit 2400`, `--val-limit 600`, the output root). Run dir
  `outputs/mechanism/e3_packed_lora/train_ep4/seed0/20261215_012221_paper_nofence_none`. So far: epoch 0 train_loss
  0.045, val_acc 0.860 (600 rows, evidence-only inputs), adapter saved; epoch 1 train_loss 0.033, val_acc 0.865,
  adapter saved; skips 0. One epoch = 13,849 s (3.85 h), so the four epochs end about 16:45, inside the 24 h wall.
  For scale only (different inputs): the every-frame trainer of B1 seed 0 had val_acc 0.700 / 0.750 at the same epochs.

## 2026-12-15 11:22 — 358481 submitted; E1 tables with the 8-epoch adapters (provisional: one cell has two seeds)

- **Job 358481** `e1_lora8_s2b` (12h_4g, 03:00:00): the missing `G19 / seq_len_128_test` cell of seed 2. Pending
  (Priority); a background waiter verifies the command line when it starts. Verdict: pending.
- **Tables:** `outputs/mechanism/e1_readers/e_tables_8ep.py` (prototype; imports the helpers of e_tables.py, so the
  same newest-finished-run rule) -> `outputs/mechanism/e1_readers/E1_8EP_TABLES.md`. Anchor: its `LoRA 3 ep` rows
  equal E1_E2_TABLES.md (positional 0.924 -> 0.933, trigger 0.890 -> 0.803). Every gate-set cell at N = 128 is the
  mean of seeds 0 and 1 until 358481 lands.
- **Reading (mean of per-type accuracies, N = 8 -> 128):**

  | group | 8 ep, every frame | 8 ep, oracle sets | 8 ep, gate sets | frozen, oracle sets |
  |---|---|---|---|---|
  | positional (7) | 0.932 -> 0.635 | 0.964 -> 0.953 | 0.833 -> 0.830 | 0.826 -> 0.820 |
  | trigger (8) | 0.897 -> 0.547 | 0.921 -> 0.888 (+ first / last rule 0.963 -> 1.000) | 0.826 -> 0.773 | 0.782 -> 0.465 |
  | other gateable (4) | 0.862 -> 0.292 | 0.753 -> 0.312 | 0.700 -> 0.297 | 0.465 -> 0.165 |
  | all gateable (19) | 0.903 -> 0.526 | 0.901 -> 0.791 | 0.802 -> 0.694 | 0.732 -> 0.533 |

- **Verdict (same as with the 3-epoch adapters, no claim changes):** the longer-trained reader still loses
  0.30-0.35 from N = 8 to 128 when it reads every frame, and is flat behind a selected set on the positional types
  (0.964 -> 0.953). Training raises the level, selection removes the slope. The four counting-heavy types fall the
  same way with or without selection (0.753 -> 0.312 behind oracle sets), so that fall is not dilution by distractors.
- **Two things that cut the other way:** (1) at N = 8 the tuned reader on every frame (0.903) beats the same reader
  behind the fitted gate (0.802); the gate wins from N = 32 on (0.751 vs 0.672) and by 0.17 at N = 128. The gap to
  oracle sets is about 0.10 at every N: that is the gate's own cost. (2) by gold count behind oracle sets,
  `steps_in_room` at count 3 is 1 / 42 (3 ep: 1 / 42) and at count 0 (empty set, text only) only 48 / 180;
  `crowd_count` at count 3 rises to 28 / 63 (3 ep: 10 / 63). A reader trained on every frame was never shown an
  evidence-only prompt; the packed-trained reader of E3 is the matched case (with the block-counting caveat above).

## 2026-12-15 15:52 — stored M3 pairs re-read as a behaviour test: the answer does not move when an evidence frame is added

- **No new job.** Tal asked for a concrete causal test of the aggregation failure. The flip-test runs of M3 (jobs
  346249 / 346250 / 346253) store the first-token answer of both members of every pair (`logits.csv`: `pred_base`,
  `pred_flip`); only the hidden-state distance had been tabulated. Script
  `outputs/mechanism/count_axis/flip_answer_table.py` (prototype) -> `outputs/mechanism/count_axis/FLIP_ANSWER.md`.
- **Gated arm (only evidence frames visible; a pair = one more evidence frame shown), frozen 7B, pooled over N:**
  `steps_in_room`: gold 0 -> 1 the answer changes in 19 / 19 pairs (right after: 19); 1 -> 2 in 0 / 11; 2 -> 3 in
  0 / 13; 3 -> 4 in 0 / 11; from 4-8 in 2 / 29. Control edit (gold kept): 0 / 33. `crowd_count`: 0 -> 1 in 9 / 10;
  1 -> 2 in 4 / 10 (never to the right number); 2 -> 3 in 0 / 12.
- **Reading:** the frozen reader answers "is there one" and not "how many": the first evidence frame moves the
  answer, each further one does not. Same picture as the count axis (oracle sets: gold 2-4 answered "1" on 29 of 40
  rows) and as the M3 regression (state change per added frame falls as count^-0.66 / -0.71, no dependence on N
  under the gate). Limits: first-token answer of the fenced gated read, 10-30 pairs per cell, counting types only;
  the comparison and ordering types were never flipped.
- 358042 (E3 trainer) running, 358481 (seed-2 cell) pending.

## 2026-12-15 16:00 — draft brief for a multi-frame reasoning campaign written (not authorised, nothing submitted)

- Tal asked for the plan. Draft: `outputs/multiframe/CAMPAIGN_BRIEF.md` (uncommitted until his OK). Classes A-D by
  how many frames the answer depends on; 8 claims; cells S1-S3 (stored runs) and L1-L4 (about 30 GPU-h; L1 = an
  evidence ladder through `--kept-from` with golds recomputed for sub-videos).
- Checked for it (CPU, login node, no model): `core.mmred.recompute_answer` reproduces the published answer on
  50 / 50 rows of all 24 types at seq 16 and 32 test; no two test rows share a video; multi-evidence rows per type at
  seq 16: 24-50 of 50.
- Correction of what I told Tal earlier today: the flip probe does NOT cover the comparison types (a strict-argmax
  type has no one-move pair, `core/data/mmred_flips.py`); they go through the ladder.
- 358042 (E3 trainer) running, 358481 (seed-2 cell) pending.

## 2026-12-15 17:52 — E3 trainer finished (358042); seed-2 cell 358481 started and verified; E3 re-reads: before

- **358042 `e3_train_s0`: COMPLETED, 15:34:54, n311 (A100), exit 0.** Run dir
  `outputs/mechanism/e3_packed_lora/train_ep4/seed0/20261215_012221_paper_nofence_none/` (report.txt,
  val_by_epoch.csv, adapter). Validation (600 rows, evidence-only prompts, seq 8 + 16) by epoch: 0.860 / 0.865 /
  **0.882** / 0.870; train loss 0.045 / 0.033 / 0.031 / 0.028; skips 0; majority 0.055. The saved adapter is the
  best epoch (epoch 2, written 13:04). For scale: the every-frame trainer of B1 (seed 0) reached 0.700-0.778 on its
  own (every-frame) validation prompts. Not comparable across prompts: the packed validation rows show evidence only.
- **358481 `e1_lora8_s2b`** started 17:49 on n321 after 6 h pending; `verify_submit.sh` PASS (seed-2 8-epoch
  adapter, `--config seq_len_128 --split test --arm plain --two-pass --kept-from e2_rules/kept/G19/seq_len_128.csv`,
  output root `e1_readers/lora_8ep/seed2/G19/seq_len_128_test`). Verdict: running.
- **E3 re-reads (the last step of the mini-plan Tal OK'd on 2026-12-14): to submit now.** The packed adapter reads
  the stored oracle (`O19`) and gate (`G19`) sets, N = 8..128, through `sbatch/mechanism/e1_lora_reread.sbatch`,
  output root `outputs/mechanism/e1_readers/lora_packed_4ep/seed0/`. Dry-run read for all 10 cells: `python -u
  legacy/v2/experiments/evaluate.py --dataset mmred --config seq_len_<N> --split test --adapter <packed adapter>
  --arm plain --two-pass --kept-from outputs/mechanism/e2_rules/kept/<family>/seq_len_<N>.csv --output <root>/
  <family>/seq_len_<N>_test`. Measured cell times of 358021 (L40S): N = 8 / 16 / 32 / 64 / 128 = 13-16 / 14-17 /
  20-23 / 35-38 / 60-66 min, so 5 GPU-h in all. Every GPU is allocated (preflight 17:51), so four short jobs for
  backfill: per family, N = 8 16 32 on `2h_2g` (`--time=02:00:00`) and N = 64 128 on `12h_4g`
  (`--time=03:30:00`); free slots 3 and 2. The wrapper skips finished cells, so a timeout or preemption costs one
  cell. Pass: 10 finished runs, parse_fail 0. Reading caveat (2026-12-14 20:14): on the dense counting types behind
  oracle sets the gold is the number of frames shown.
- **Submitted 2026-12-15 17:52** (`-p l40s-public,a100-public,l40s-shared,rtx6k-shared --exclude=n317 --export=ALL`, env
  `ADAPTER=<packed adapter> SEED=0 OUTPUT_ROOT=outputs/mechanism/e1_readers/lora_packed_4ep/seed0`):
  **358655** `e3_read_O19a` (`2h_2g`, 02:00:00, `FAMILIES=O19 NLIST="8 16 32"`), **358656** `e3_read_O19b`
  (`12h_4g`, 03:30:00, `FAMILIES=O19 NLIST="64 128"`), **358657** `e3_read_G19a` (`2h_2g`, G19, 8 16 32),
  **358658** `e3_read_G19b` (`12h_4g`, G19, 64 128). Logs `logs/e3_read_<family><a|b>-<id>.out`. All pending
  (Priority / Resources). A background waiter verifies each command line at start. Verdict: pending.

## 2026-12-15 17:56 — correction of the 15:52 entry (FLIP_ANSWER.md, `crowd_count` "right after")

- The "right after" column scored every pair as gold + 1. A `crowd_count` edit is the first one-character move
  that changes the gold, up or down, so that scoring was wrong for the pairs where the gold falls.
  `flip_answer_table.py` now reads the stored margin on the second member's own gold (`margin_flip` > 0);
  FLIP_ANSWER.md regenerated. Changed cells: gated gold 1: 0 -> 3 of 10 right after, gold 2: 0 -> 2 of 12; plain
  gold 1: 0 -> 3, gold 2: 0 -> 1. So "1 -> 2 in 4 / 10 (never to the right number)" above should read "gold 1: the
  answer changes in 4 / 10, right after in 3 / 10". The "answer changed" column, every `steps_in_room` cell and the
  reading (the first evidence frame moves the answer, later ones do not) are unchanged.
- Branch note: the working tree is on `master` since Tal's checkout and pull at 16:31 (PR #7 merged by Tal);
  commits from `bf2964f` on are local to `master`, not pushed.

## 2026-12-15 20:12 — E3 re-reads done (358655-58), seed-2 cell done (358481): after

- **All five jobs COMPLETED, exit 0, cells failed 0** (sacct): 358481 `e1_lora8_s2b` 01:30:17 n321; 358655
  `e3_read_O19a` 01:37:19 n321; 358656 `e3_read_O19b` 02:04:44 n321; 358657 `e3_read_G19a` 01:34:18 n322; 358658
  `e3_read_G19b` 01:57:21 n321. They started within 10 minutes of submission; `verify_submit.sh` PASS on each
  (adapter, `--arm plain --two-pass`, kept file, output root). 7.2 GPU-h for the four re-reads (python starts
  were slow: 01:34 for three cells that took 53 min on 2026-12-14).
- **Run dirs:** `outputs/mechanism/e1_readers/lora_packed_4ep/seed0/{O19,G19}/seq_len_<N>_test/<stamp>_faithful_
  twopass_kept-from/` (10 runs, 950 rows each, parse_fail 0);
  `outputs/mechanism/e1_readers/lora_8ep/seed2/G19/seq_len_128_test/20261215_175533_faithful_twopass_kept-from/`.
- **E1 with the 8-epoch adapters, now three seeds in every cell** (`E1_8EP_TABLES.md` regenerated): gate sets at
  N = 128: all 19 types 0.678 (two seeds: 0.694), trigger 0.738 (0.773), other gateable 0.292 (0.297), positional
  0.830 (unchanged). No verdict changes.
- **E3 tables:** `outputs/mechanism/e3_packed_lora/e3_tables.py` (prototype, not committed) ->
  `outputs/mechanism/e3_packed_lora/E3_TABLES.md`. Anchor met (frozen and 8-epoch rows equal E1_8EP_TABLES.md).
  Evidence-trained reader (4 epochs, seed 0) against the every-frame-trained reader (8 epochs, seed 0), N = 8 -> 128:

  | sets, group | every-frame-trained | evidence-trained |
  |---|---|---|
  | oracle, all 19 | 0.913 -> 0.815 | 0.976 -> 0.858 |
  | oracle, positional (7) | 0.977 -> 0.951 | 0.983 -> 0.983 |
  | oracle, trigger (8) | 0.943 -> 0.960 | 0.985 -> 0.970 |
  | oracle, other gateable (4) | 0.740 -> 0.285 | 0.945 -> 0.415 |
  | gate, all 19 | 0.812 -> 0.687 | 0.859 -> 0.703 |
  | gate, other gateable (4) | 0.680 -> 0.265 | 0.870 -> 0.360 |

- **Counting types, by frames shown (oracle sets, seed 0, pooled over N):** the evidence-trained reader is right on
  `steps_in_room` 148 / 148 rows with 0-8 frames shown, 44 / 57 at 9-16, 1 / 45 at 17+; `crowd_count` 136 / 136,
  44 / 53, 3 / 61. The every-frame-trained reader: `steps_in_room` 21 / 148, 3 / 57, 0 / 45.
- **It tallies the frames shown, it does not read them:** behind the GATE's sets its answer equals the number of
  frames in the kept set on `crowd_count` 170 / 170 rows up to 8 frames (right on 79 / 170) and on
  `steps_in_room` 155 / 156 (right on 127 / 156). So behind the gate its counting accuracy is the gate's exact-set
  rate (`crowd_count` 0.86 -> 0.00, `steps_in_room` 0.94 -> 0.24 over N = 8 -> 128). Same behaviour as the
  SOFTGATE verdict of 2026-09-21 (content-blind block counter), now in the packed two-pass read.
- **Comparison types** (`who_spend`, `crowded_room`): no gain from evidence-only training (oracle sets, 5-8
  frames 75 / 98 against 90 / 98; 17+ frames 123 / 198 against 105 / 198). First / last types: both readers 0.97+.
- **Verdict:** training the reader on evidence-only prompts repairs counting behind exact sets INSIDE the trained
  range (at most 16 frames shown) by counting images, and not past it (4 / 106 at 17+ frames). This corrects what
  I told Tal today ("counting is the only class no reader repairs inside its training range"): true for readers
  trained on every frame, false for this one. Whether such a reader is ever part of the method is Tal's decision
  (standing rule of 2026-12-12); reported, nothing changed in the method. One seed.
