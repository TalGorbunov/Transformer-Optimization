---
name: sbatch-submit
description: >-
  Submit, dry-run, verify and monitor SLURM jobs on the lab cluster for this repo: choosing
  partition / QOS / --time / --mem, the sbatch/ wrapper and --export conventions, the post-submit
  command-line check, and diagnosing jobs that pend, time out, OOM or stall. Use it whenever the user
  wants to run, launch, submit, queue, kick off, smoke-test, train, evaluate or re-run anything on a
  GPU or "on the cluster", mentions sbatch / slurm / squeue / sacct / QOS / partition / walltime /
  node, asks why a job is pending or died, or wants a new sbatch wrapper written. Also load it when
  proposing any GPU experiment, because the plan Tal OKs must name partition, QOS, walltime and cost.
---

# sbatch-submit: running jobs on the lab SLURM cluster

Everything in this repo that touches a GPU goes through `sbatch` with a wrapper from `sbatch/`.
This skill is the submit loop that avoids the failures the project has already paid for: a
forgotten `--time` killed the first full trainer at 2 h, a comma in `--export` ran three campaigns
on partial inputs, and one node silently ate 16 GPU-hours. Run the loop end to end. The verify
step is the only cheap moment to catch a wrong command line.

## The loop

1. **Plan, then wait for OK.** Before a GPU submission, say what runs, on which partition + QOS,
   how long (`--time`), how much memory, and the expected GPU-hours. Tal OKs it (CLAUDE.md §5).
   Right-size first: a `--limit` smoke on `2h_2g` before the real run. CPU jobs on `4h_0g` need no OK.
2. **Preflight.** `bash .claude/skills/sbatch-submit/scripts/preflight.sh` prints free GPUs per
   node, your queue and a per-QOS table CAP / RUN / PEND / FREE. Pick a partition with free GPUs
   and a QOS with a FREE slot whose walltime cap fits. **For a batch, count first**: never queue
   more jobs on one QOS than its FREE column (the caps are per user, running + pending); spread
   single-GPU jobs over `12h_4g` → `24h_1g` → `24h_4g` → `4d_1g` → `72h_8g` (all accept 1-GPU jobs),
   or chain several cells inside one job (`sbatch/scaleup_cells.sbatch` loops `NLIST` and
   `sbatch/mechanism/chain.sbatch` runs the lines of a cell file in one python process). Total single-GPU concurrency is about 19 jobs; a bigger batch waits no matter what.
3. **Dry-run the wrapper.** `SLURM_SUBMIT_DIR=$PWD DRY_RUN=1 bash sbatch/<wrapper>.sbatch` prints
   the assembled command without running it. Read the flags, paths, `--limit` and output dir.
4. **Submit.**
   ```bash
   sbatch --nodes=1 -p <partition> --qos=<qos> --time=HH:MM:SS [--exclude=n317] \
     --export=ALL,SPLIT=seq_len_8_train,LIMIT=50,QTYPES_FILE=path/to/list.txt \
     sbatch/<wrapper>.sbatch
   ```
   Always pass `--time` and `--nodes=1` (the wrappers' headers carry it since 2026-12; a submit without it is
   refused). Never a comma inside an `--export` value. Note the job id.
5. **Verify.** `bash .claude/skills/sbatch-submit/scripts/verify_submit.sh <jobid> "--limit 50" "--epochs 5"`
   waits for the log and checks that each quoted substring appears in the executed command line and
   that DRY_RUN did not leak in. A MISSING line means the job is running the wrong thing: `scancel` it.
6. **Monitor.** `squeue -u $USER`; `sacct -j <id> --format=JobID,JobName,State,Elapsed,MaxRSS,NodeList`;
   `tail -f logs/<jobname>-<id>.out` (run_logged also tees into `<run dir>/runner-<id>.log`).
   No output for over an hour after model load means check the node before extending anything.
7. **Collect.** Results live in `outputs/<group>/<name>/<YYYYMMDD_HHMMSS>*/report.txt`. Smokes go to
   `outputs/_scratch/`. When a run becomes canonical, update `outputs/<group>/INDEX.md`. RESULTS.md
   is appended only when Tal says "log this".

## Choosing partition, QOS, time, memory

| Partition | GPUs | Notes |
|-----------|------|-------|
| `l40s-shared` | L40S 48 GB, n321 + n322 | default; **n321 is preemptible** (owner partition `l40s-benisty`) |
| `l40s-public` | L40S 48 GB, n322 only | no owner partition; no preemption seen here 2026-12-01..10 (218 job-hours only) |
| `cpu-amd` | no GPU; n306–313, n322 | the only partition that takes a CPU job; lowest priority tier |
| `a100-public` | A100 **40 GB** (not 80), 9 nodes | usually idle; the 4-bit 7B fits |
| `h200-shared` | H200 140 GB, 1 node | biggest; usually busiest |
| `rtx6k-shared` | RTX6000 48 GB, 2 nodes | overflow; **`--exclude=n317`** (silent stalls) |

| QOS | Wall | GPU cap | Jobs/user | Per-job caps | Use for |
|-----|------|---------|-----------|--------------|---------|
| `4h_0g` | 4 h | 0 | 10 queued | cpu ≤ 8, mem ≤ 16G | data prep, tarballs, copies, fits, plots |
| `2h_2g` | 2 h | 2 per user total | 3 | user-wide mem 240G | smokes, short evals |
| `12h_4g` | 12 h | 4 | 3 | | standard GPU runs |
| `24h_1g` | 24 h | 1 | 4 | cpu ≤ 32, mem ≤ 275G | long single-GPU; first overflow |
| `4d_1g` | 4 d | 1 | 8 | cpu ≤ 32, mem ≤ 275G | many parallel single-GPU slots |
| `24h_4g` / `72h_8g` | 24 h / 72 h | 4 / 8 | 3 / 1 | | multi-GPU **or** overflow for 1-GPU jobs (verified 2026-09-22) |
| `contrib` | 7 d | | | | ask Tal first |

Decision guide:
- **CPU job:** `-p cpu-amd --qos=4h_0g --time=04:00:00` with `--mem` ≤ 16G and `--cpus-per-task` ≤ 8 (the CPU
  wrappers' headers say this; every other partition refuses a job without a GPU). cpu-amd starves in daytime
  (2026-12-09: 54 jobs pending, none running): expect a CPU job to run at night, or ride it on a GPU job that
  runs anyway with `SIDE="<command>"` (`sbatch/mechanism/chain.sbatch`, `start_side` / `finish_side` in
  common.sh; output in `logs/<name>-<id>.side.out`). Never request a GPU only for a side task. The golden tests
  compare bytes and need the goldens' CPU family (the a100 nodes): `--exclude=n322`, or SIDE on an a100 job.
- **GPU smoke under 2 h:** `--qos=2h_2g`. The cap is 2 GPUs total per user, so a third 1-GPU smoke
  pends on QOSMaxGRESPerUser even with idle nodes. Overflow to `24h_1g`.
- **Standard run under 12 h:** `--qos=12h_4g --time=<needed>`.
- **Long single-GPU (trainers, N=128 ladders):** `--qos=24h_1g` (4 slots), then `4d_1g` (8 slots),
  then `24h_4g` (3) and `72h_8g` (1) — the multi-GPU QOS take 1-GPU jobs and are usually empty.
- **A pending job stuck on a cap** (reason `QOSMaxJobsPerUserLimit` / `QOSMaxGRESPerUser`) can no longer be
  moved: since 2026-12 `scontrol update JobId=<id> QOS=… / Partition=…` is refused ("resource, partition,
  account or QOS changes require a new submission"; only time, name and comment can be updated). `scancel` it
  and resubmit with the full request. Look at `squeue` first: do not cancel a job that has just started.
  Reasons `Resources` / `Priority` mean the GPUs themselves are busy.
- **Preemption.** `PreemptType=preempt/qos`: jobs on the `contrib` QOS preempt every regular QOS, and `contrib`
  runs only on owner partitions. So nearly all preemptions (the job is requeued from zero) happen on a node that
  has an owner partition: n321 (`l40s-benisty`), n315 (`h200-dds`), n317–318 (`rtx6k-shocher`), n319–320
  (`b200-sharir`). **The other nodes are rarer, not safe**: `sacct -a -X -D --state=PREEMPTED` for 2026-12-01..10
  counts one preemption per 14 GPU job-hours on n321, one per 580 on `a100-public` (21 events) and one per 460
  for `l40s-shared` jobs on n322 (3 events; one job had run 3.6 days); no `contrib` job starts on those nodes at
  the time, so the cause is not visible to a user. **A job longer than about an hour that cannot resume goes to
  `-p l40s-public,a100-public`** (two 8-epoch trainers restarted from zero three times in four hours on n321,
  2026-12-10), and a 78 h job there still has about a 1 in 8 chance of one restart: plan the date with that.
  `evaluate.py` and `gate_capture.py` resume (`--resume`).
- **N=128 at 512 px (≈ 41.8k tokens):** a masked (fenced/gated) forward needs h200 (`--mem 96G`,
  the [S,S] mask alone is 7 GB fp32 + 3.5 GB bf16); mask-free arms (paper / question-first layouts,
  `model.generate`) run on the 40 GB A100s. Split the arms across jobs so the h200's single free
  GPU is not a serial bottleneck for cells that do not need it.
- **Partition:** the 4-bit 7B fits every GPU here including the 40 GB A100s. Prefer whatever
  preflight shows idle. Listing several (`-p a100-public,l40s-public,rtx6k-shared`) starts fastest
  on a busy day. Long single-shot runs prefer l40s/a100/h200 over rtx6k because a NODE_FAIL loses a
  run whose summary is written only at the end.
- **Memory:** 48G covers the 4-bit 7B trainer and evals. Ask for more only with a reason, since
  `2h_2g` also has a per-user memory cap and a fat smoke blocks the second slot.

## Datasets and backbones (SCALEUP, 2026-09-23)

`sbatch/evaluate.sbatch` and `sbatch/gate_capture.sbatch` take `DATASET` (`mmred` default | `herbench` |
`minerva`) and `BACKBONE` (`qwen2.5-vl-7b` default; `internvl3.5-8b`, `gemma-3-12b` when their specs land).
MMReD cells keep `SPLIT=seq_len_<N>_<split>` and `stage_split`; video cells take `PROTOCOL=planted|uniform`
and `N=8|16|32|64|128` and go through `stage_video` (copies `json/` and untars `pool.tar` + `evidence.tar`
from `data/herbench_v2` or `data/minerva` onto the NVMe; `STAGE=0` reads /rg directly). `ARM=plain|qfirst|
fenced_qlast|fenced_qfirst|gated` replaces `LAYOUT`/`FENCE`/`GATE`. Run dirs default to
`outputs/scaleup/<dataset>/<backbone>/<stage>/<protocol>_N<k>/…`; ledger `outputs/scaleup/jobs.tsv`.
Data prep: `sbatch/prepare_video.sbatch` (`4h_0g`, `STAGES="videos frames tar verify"`); the `rows` stage
and the MINERVA blob fetch need the network, so they run nice'd on the login node (I/O, not compute).
Token budgets per 512 px frame differ by backbone (Qwen 324 on square frames, ~180 on 16:9; InternVL
256; Gemma 256); the N=128 masked-forward rule (h200) applies per token count, not per N.

UNIT baseline (2026-10-06, `docs/UNIT_BASELINE_2026-10-06.md`): `sbatch/unit_baseline.sbatch` runs the two
unfenced regimes — `REGIME=T` (no frames) and `REGIME=E` (`evaluate.py --unit <frame|clip3_d1|clip5_d1|clip5_d2|clip9_d2>`,
evidence units only) — with `UNITS="…"` chained in one job, `RES=lo|hi` (the backbone's own resolution modes),
`QIDS_FILE` (HERBench: `sbatch/lib/splits/qids_herbench_native582.txt`) or `PER_QTYPE`; MMReD takes `SPLIT`. Wave script
`legacy/v3/sbatch/unit_submit.sh <herbench|minerva|vnbench|mmred> <backbone> <T|E|all>` (retired from the root). Units are read from /rg (`units_native/`,
not tarred; `STAGE_DATA=0`). The regime-D judge (the closed own-yes/no gate) runs only from `legacy/v2/`.
Data prep for the units: `sbatch/prepare_video.sbatch` with `STAGES="units verify_units"` and
`EXTRA="--qids-file <file>"` (4h_0g; one decode pass per video; resumable). Every E / D cell is mask-free and
single-GPU: a 45-frame clip9_d2 prompt at 1 MP is ~55 K tokens, still one forward on a 40 GB A100 in 4-bit.

Two-pass cells (2026-10-11 onward): `sbatch/scaleup_cells.sbatch STAGE=s4` (`--arm gated --fast --two-pass`, oracle or
`GATE_NPZ=<gate_fit --save-gate npz>` with `GATE_TAG` and `EXTRA="--qids-file <fold>"`; `POSITIONS` / `MASK` / `CAPTIONS` /
`MERGE=1` are the read-geometry ablations) on the video datasets; the MMReD ladder goes through
`legacy/v3/sbatch/mmred_ladder_submit.sh oracle|gated` (retired from the root; evaluate.sbatch with `ARM=gated FAST=1 EXTRA="--two-pass ..."`). A reader swap
re-reads stored kept sets with `EXTRA="--two-pass --kept-from <eval.csv>..."` and `ARM=plain`, no `FAST`.

## Rules and the incident behind each

- **`--time` on every GPU submit.** Every partition's DefaultTime is 2 h and a QOS only caps walltime,
  never raises it. Job 127802, the first full trainer, hit TIMEOUT at 2:00:18 mid-epoch.
- **No comma inside any `--export` value, `EXTRA` included.** sbatch splits on commas with no escape:
  `EXTRA="--tasks count,exists"` arrives as `--tasks count` and the job "succeeds" on partial
  inputs. Lists go in a file (`*_FILE=path`) or space-separated; the wrapper joins them. Struck
  three times on 2026-07-10 and twice on 2026-09-21.
- **No `--wrap`, no `--account`.** The cli_filter plugin rejects `--wrap`, and an explicit
  `--account=shocher_partition` is rejected on l40s-shared. Submit wrapper files under the default account.
- **`--exclude=n317` on rtx6k-shared.** It hangs GPU jobs silently after model load (2026-09-15,
  about 16 GPU-hours lost across three ladders). n318 is fine.
- **Heavy work never on the login node.** Copies and tarballs go through `legacy/v3/sbatch/migrate/`.
- **Headline training data is official MMReD at seq_len ≤ 16 only.** Longer splits are test-only.
- **Check `DRY_RUN` is not exported in your shell** before a real submit; `--export=ALL` carries it
  into the job and run_logged turns the job into a no-op.

## Failure decoder

| Symptom | Cause | Do |
|---|---|---|
| `TIMEOUT` with Elapsed ≈ 2:00:xx | no `--time` | resubmit with `--time` |
| pending, reason `QOSMaxGRESPerUser` or `QOSMaxJobsPerUserLimit` | QOS slot cap (per user, running + pending) | `scancel` and resubmit on a QOS with FREE > 0 (preflight table; `scontrol update QOS=` is refused since 2026-12); next time count slots before the batch |
| pending, reason `Resources` or `Priority` | the GPUs are busy, not a cap | wait, or cancel and resubmit with a partition list that has free GPUs |
| `PREEMPTED` in `sacct -D`, the job back in the queue with `Restarts=N`, reason `BeginTime` | a `contrib` job took the GPU on an owner node (n321, n315, n317–318, n319–320); rarely the same state on a public node (cause not visible) | on an owner node: cancel while pending and resubmit with `-p l40s-public,a100-public`; on a public node: let the requeue run; nothing to debug in the code |
| `sbatch: error: cli_filter plugin terminated with error` on a CPU wrapper, or `allocation failure` | no `--nodes=1`, or a CPU job outside `cpu-amd` | `--nodes=1`; CPU jobs `-p cpu-amd --qos=4h_0g` |
| `RuntimeError: No CUDA GPUs are available` within a minute of start, sibling jobs on the same node fine | node GRES hiccup (n314, 2026-09-22, two jobs) | resubmit (a different partition is safest); nothing to debug in the code |
| CUDA OOM "Tried to allocate 40–50 GiB" inside `scaled_dot_product_attention` on a mask-free long prompt | `sdpa_kernel([EFFICIENT, MATH])` wrapped a forward that has no 4-D mask, so MATH materialised the full [H,S,S] score matrix | restrict the backend context to masked forwards; mask-free forwards use the default (FLASH) path — fixed in probe_hahn / probe_attention / gate_capture 2026-09-22 |
| `cli_filter plugin terminated with error` at submit | `--wrap` or `--account` | wrapper file, no account line |
| rejected on `4h_0g` (`QOSMaxMemoryPerJob` / cpu) | `--mem` > 16G or cpus > 8 | lower it |
| CUDA OOM "total capacity 39.49 GiB" | a100-public is 40 GB | fine for 4-bit 7B; bigger models go to h200 |
| log silent for > 1 h after model load, no traceback | node stall (n317) | `sacct … NodeList`; scancel; resubmit with `--exclude` |
| executed cmd shorter than intended, flags missing | comma in `--export` | scancel; move the list to a `*_FILE` |
| `[DRY_RUN] not executing` in a real job's log | `DRY_RUN=1` exported in the shell | `unset DRY_RUN`; resubmit |
| `NODE_FAIL` mid-run | node blip | resubmit; nothing to debug |
| process in state `D`, wchan `rpc_wait_bit_killable`, GPU memory ~4 MiB for > 10 min after start; `import torch, transformers` takes minutes (49 s on the login node on a normal day); cluster packed (60+ pending on a100) | `/home` NFS (hpc-nfs1: `.venv`, HF cache) saturated by everyone's model loads (2026-10-11 evening, n306 and athena-post) | nothing to fix in code: a python start (imports + model load) takes ~30 min instead of ~5, row loops (frames on `/rg`) run at normal speed; budget smokes at ~40 min per chained step and give long jobs the walltime headroom; `TORCHINDUCTOR_COMPILE_THREADS=1` (common.sh) stops the 300 s exit wait on torch's compile-worker pool that short runs hit |
| pending, reason `ReqNodeNotAvail, May be reserved or down` / `Nodes required for job are DOWN` | the partition's nodes are draining (`sinfo -N -O NodeHost,StateLong,Reason` shows e.g. `admin_maint`; l40s 2026-09-23) | cancel and resubmit with a partition list (`-p a100-public,l40s-public`) so the scheduler picks whatever is up |
| `MISMATCH` in copy_tree / tar_split logs | partial copy | resubmit the same SRC/DST (idempotent) |
| completed job, degenerate decodes | eval-mode / checkpoint mismatch, not hardware | spot-check decode samples early |
| GPU memory grows row after row (`srun --jobid=<id> --overlap nvidia-smi` shows tens of MB more per row), OOM hundreds of rows in | a forward outside `torch.inference_mode()` / `no_grad` (autograd state kept per step; 2026-10-12, the first variant-2 read) | wrap every new forward in `torch.inference_mode()`; a smoke of 9 rows cannot show this, so probe memory at ~100 and ~400 rows of a long run |

## Writing a new wrapper

Copy `.claude/skills/sbatch-submit/assets/wrapper_template.sbatch` to `sbatch/<entrypoint>.sbatch`,
one wrapper per `experiments/` file with the same name. The conventions the template encodes:

- The `#SBATCH` header carries a sane default partition, QOS, **`--time`** and memory. The CLI
  overrides all of them, so the header is the safety net, not the plan.
- `source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"` comes first: repo-root cd, `.venv`,
  `HF_HUB_OFFLINE=1`, and the two helpers. sbatch copies the script elsewhere, so every path is
  relative to `$SLURM_SUBMIT_DIR`, never to `$0`.
- Every knob is an env var with a default. Lists come from `*_FILE` files, never comma strings.
- `stage_split <split>` before the python call when the job reads frames: it unpacks the per-split
  tarball onto the node's NVMe and exports `DATA_ROOT`. `STAGE=0` skips it.
- `OUTPUT` defaults to a timestamped dir under `outputs/<group>/<name>/`, and
  `run_logged "$OUTPUT" python -u …` gives `DRY_RUN=1` support plus the tee'd log.
- The docstring lists the knobs, one example submit line, and the anchor numbers the script must
  reproduce. Flag names must match the entrypoint's argparse; check with `--help` before the dry-run.

Then dry-run it, run a `--limit` smoke, then the real thing.

## Batch submissions (the 2026-09-22 incident)

A 17-job wave queued 4 jobs on `12h_4g` (cap 3) and 5 on `24h_1g` (cap 4), and the N=128 wave
put five jobs behind the h200's one free GPU. The rules above encode the fix: read the FREE column
before a batch, spread across QOS by remaining slots, chain cells inside one job when the batch is
bigger than ~19, cancel and resubmit jobs stuck on a cap, and send only masked N=128 forwards
to the h200. `legacy/v3/sbatch/diag_submit_tier0.sh` (the D1 / D4 / grid waves) is an example of a wave script that records every job id
in `outputs/<group>/jobs.tsv` so a monitor can follow them.

## Provenance

The tables were re-verified on 2026-09-21 with `sacctmgr show qos` and `scontrol show partition`; the preemption
rule, the `cpu-amd` partition, `--nodes=1` and the refused `scontrol update` were found on 2026-12-08..10
(`scontrol show config | grep -i preempt`, `sacctmgr show qos format=Name,Priority,Preempt`).
sinfo also lists `b200-shared`, `rtx6k-shocher` and `h200-dds`; nothing from this repo has run on
them, so ask Tal before using one. When a cap looks wrong, re-run
`sacctmgr show qos format=Name,MaxWall,MaxTRESPU%30,MaxTRESPJ%30,MaxJobsPU` instead of trusting the table.

## The chain runner, the side task and the status command (2026-12)

- **`sbatch/mechanism/chain.sbatch`** runs the commands of one cell file (`sbatch/mechanism/cells/<cell>.txt`, one
  `experiments/<script>.py <flags>` per line) in ONE python process (`sbatch/lib/run_chain.py`): on a loaded /home a
  python start costs 5–16 minutes, and a cell is many short runs. The log marks `=== i/n`, `[run_logged] cmd:`,
  `--- i/n …: ok in Ns`, `CHAIN PASSED a/b`; a finished command leaves `<--output>/.chain_done`, so a resubmit runs
  only what is left. `REUSE_MODEL=1` loads a backbone once for the commands that share it.
- **Hazard: a chain imports `core/` and `experiments/` from the working tree, command by command.** Never commit a
  change under `core/`, `experiments/` or `sbatch/lib/` while a chain that started before the commit is running.
  Prove a change on a draft tree (`git archive HEAD | tar -x` into `outputs/restructure/draft/<name>/`, then
  `REPO_ROOT=<draft> PYTHONPATH=<draft> SLURM_SUBMIT_DIR=<draft> bash <draft>/sbatch/tests.sbatch`) and copy it in
  when the queue is quiet.
- **`verify_submit.sh` reads the FIRST command line of a log.** On a chain whose first commands are skipped as done
  it prints a false MISSING: read the `[run_logged] cmd:` line of the step that ran.
- **`bash sbatch/mechanism/status.sh [jobid]`**: per job in the queue, the wrapper, the cell file, the step it is on
  with its python command, the log to tail and the newest run dir. Read live from squeue and the log.
- **InternVL probes need `--res lo`** (one tile, 259 tokens per frame); without it the dynamic tiling gives
  772–3,340 tokens per frame. The InternVL cells of the mechanism paper (M2, M4) are at one tile.
- A dry-run (`DRY_RUN=1`) creates nothing since 2026-12; `STAGE=0` keeps it from staging data.
