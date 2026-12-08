# RESTRUCTURE — state log (append-only, newest last)

Brief: `outputs/restructure/CAMPAIGN_BRIEF.md`. One entry before and after every step and every job.

## 2026-12-08 — campaign opened

**Decisions (Tal, 2026-12-08).** Restructure in place (no fresh rewrite). The agent works autonomously on branch
`restructure-2026-12`, one commit per step, proofs in the commit message and here; Tal reviews PR-style. A failed
proof stops the sequence (no fix stacked on top). R8, R10, R11 are the labelled behaviour changes; every other
step is a refactor with no behaviour change. R15 (docs) is a separate commit for Tal's review. Part B
(`outputs/mechanism/`) is pre-authorised and starts per cell as its dependencies turn green. Schedule guard:
R1–R9 green by 2026-12-15, else R12–R14 are deferred.

**Starting commit.** `0dc2110` on `cleanup-2026-10-20`, tree clean. Its message ("added attention graphing and
hahn exps") is misleading: it is the Oct-20 cleanup (47 files, −2,730 lines) that carries out
`legacy/v2/ARCHIVE_MAP.md` §2. Branch `restructure-2026-12` created off it (no commit of its own).

**Audit findings (the plan's, re-checked against the tree at `0dc2110`).**
- `experiments/evaluate.py` (837 lines): `main()` runs from line 435 to 833; three per-row branches
  (`--kept-from`, `--fast`, dense) each build their own record dict with a different column set; `eval.csv`,
  `summary.csv` and `report.txt` are written only after the loop, so a walltime kill loses every row.
- No shared run harness: dataset / split resolution, `--frame-set` handling (`hasattr(spec, "frame_set")`),
  row selection and model loading are pasted into `evaluate.py`, `gate_capture.py` and `probe_attention.py`;
  dataset identity is tested by name (`spec.name == "mmred"`, `split_name.startswith(("planted_", "isolated_"))`).
- The method's building blocks (`Reader`, `ReadGeometry`, `two_pass_read`, `LinearGate`, `load_gate`, the letter
  readout) live in `experiments/evaluate.py:89-432`; `probe_attention.py` and two tests import them from a script.
- `core/model.py` ↔ `core/backbones/base.py` import each other (`base.py` imports `ModelRuntime`,
  `get_rope_index_fn`, `text_config` from `model.py`; `model.py` imports `base.load_runtime` lazily).
- Diagnostics are hard-coded: `probe_attention.py` refuses any backbone whose family is not `qwen2.5-vl`
  (`row_attention` recomputes Qwen's M-RoPE rows from q_proj / k_proj hooks); `probe_hahn.py` takes MMReD rows
  only, three qtypes, through the Qwen-named `core.model.load_runtime`.
- Four masked dense forwards (evaluate `first_logits_fenced`, gate_capture, probe_attention, probe_hahn
  `capture`) repeat the same set-mask / sdpa-kernel / clear-mask block; two of them rebuild the mask and
  positions by hand instead of `bb.fenced_setup`.
- `core.mmred.stratified_order` duplicates `core.data.base.stratified_order` (pinned equal by a test).
- `legacy/v2/ARCHIVE_MAP.md` says the root's `core/` is proven equal by `tests/test_legacy_v2_parity.py`; that
  file is not in `tests/` at `0dc2110`.

**Set-up done.** Branch created; this file, `CAMPAIGN_BRIEF.md` and `INDEX.md` written (they ride in the R1
commit); `outputs/mechanism/{CAMPAIGN_BRIEF,STATE,INDEX}.md` written.

## Steps

| # | status | commit | proof |
|---|---|---|---|
| R1 | green | `74a628f` | `diff -r` of core/ experiments/ sbatch/ tests/ vs legacy/v3/: empty (97 tracked files = 97 copied) |
| R2 | green | (this commit) | goldens (30 evaluate + 6 capture + 9 probe scenarios) byte-equal in two check runs on two nodes (jobs 344193 n308, 344194 n312: 3/3 each); baseline suite 13/13 (job 344090) |
| R3 | pending | | |
| R4 | pending | | |
| R5 | pending | | |
| R6 | pending | | |
| R7 | pending | | |
| R8 | pending | | |
| R9 | pending | | |
| R10 | pending | | |
| R11 | pending | | |
| R12 | pending | | |
| R13 | pending | | |
| R14 | pending | | |
| R15 | pending | | |

## Log

### 2026-12-08 R1 — freeze legacy/v3
- Before: tree clean at `0dc2110`.
- Did: `git archive 0dc2110 core experiments sbatch tests | tar -x -C legacy/v3` (tracked files only; no
  `__pycache__`, no `sbatch/migrate/*.submitted`); wrote `legacy/v3/ARCHIVE_MAP.md` (skeleton; notes the mislabelled
  `0dc2110`); wrote the two campaign groups' `CAMPAIGN_BRIEF.md` / `STATE.md` / `INDEX.md`.
- Proof: `diff -r -x __pycache__ -x '*.submitted' <tree> legacy/v3/<tree>` empty for all four trees; 97 tracked
  files, 97 files copied. **GREEN.**

### 2026-12-08 R2 — characterisation tests (in progress)
- Before: `74a628f` (R1). Baseline CPU suite on untouched code: job 344032 (`-p cpu-amd --qos=4h_0g`).
- Cluster changes found: sbatch now needs `--nodes=1` on every submit, and CPU jobs must go to `-p cpu-amd` with
  `--qos=4h_0g` (the `l40s-shared` header of `sbatch/tests.sbatch` is rejected). Both are passed on the command
  line for now; the wrapper headers and the skill are corrected at R13 / R15.
- Writing: `tests/_golden.py` (tiny random Qwen injected through `bb.load_runtime`, two synthetic data roots, byte
  comparison), `tests/test_evaluate_golden.py` (30 scenarios), `tests/test_capture_golden.py` (6),
  `tests/test_probe_golden.py` (9: 6 photograph + 3 flip probe), fixture `tests/golden/fixtures/` (28 real MMReD
  seq_len_8 test rows, 4 of each of 7 qtypes). Golden-writing job 344041.

### 2026-12-08 R3 — parity wrapper (job submitted early; the code under test is untouched by R2)
- Wrote `sbatch/parity.sbatch` + `sbatch/lib/parity_diff.py`, qids files `sbatch/lib/splits/qids_parity_mmred_seq8.txt`
  (200) and `qids_parity_vnbench_foldA.txt` (150). Dry-run printed the eight intended commands.
- Job submitted on `a100-public` (the stored anchors' GPU type: 156676 n311, 177259 n309, 231609 n307),
  `--qos=12h_4g --time=04:00:00`: **job 344050**, run dir `outputs/restructure/parity/<stamp>_344050/`.

### 2026-12-08 R2 — first golden run (job 344041) and what it showed
- Job 344041 (cpu-amd n306, 1 h wall): `test_evaluate_golden` wrote 30 scenarios, `test_capture_golden` wrote 6,
  then the job hit TIMEOUT inside `test_probe_golden` (every python start costs minutes on `/home` today). No test
  failed. Probe goldens resubmitted alone: **job 344157** (`golden_probe`, 3.5 h wall).
- Baseline suite 344032 hit TIMEOUT at 40 min after four files (all passing); rerun as **job 344090** (13 original
  test files, 3 h wall).
- Reading the goldens found a coverage hole: the synthetic fitted gate (random weights, mu 0, sd 1) kept **zero**
  blocks in all four `--gate-npz` scenarios, because a random model's slot states are nearly one vector. Fixed in
  the test only: the gate is now standardised on a `gate_capture` of the same rows (one gate per dataset), so
  about half the blocks are kept. The run-1 goldens are saved outside the repo (session scratchpad
  `golden_run1/`); the rewrite **job 344161** (`golden_eval2`) doubles as the first repeat for the 26 unchanged
  scenarios (they must come back byte-equal to run 1).
- Root `core/` and `experiments/` are still untouched.

### 2026-12-08 R3 — parity job 344050, first cell
- `mmred_plain` (200 rows): A (legacy/v3) vs B (root) **IDENTICAL** on (qid, raw, pred, kept); against the stored
  run 156676, `pred` and `correct` equal on 200/200 rows (0.435 on these rows, inside the stored interval). About
  35 min per side at today's load speed, so the 4 h wall may cut the fourth cell; if so it reruns with `CELLS=`.

### 2026-12-09 R2 — GREEN
- Goldens written from untouched code: evaluate 30 scenarios (jobs 344041 / 344161), capture 6 (344041), probe 9
  (344157, 19 min alone). 190 files, 1.1 MB under `tests/golden/`.
- Proof "two runs byte-equal": check-mode runs of all three golden tests, **job 344193 (n308)** and **job 344194
  (n312)**: `TESTS PASSED 3/3` each (65 min each). With the writing runs on n306 / n307 / n322 that is four nodes;
  the 26 evaluate scenarios untouched by the gate fix were already byte-equal between run 1 (n306) and the
  rewrite (n322).
- Baseline: the 13 original test files pass on untouched code (job 344090, 92 min).
- What the goldens pin: every file of the run dir of each scenario (`config.json`, `eval.csv`, `summary.csv`,
  `report.txt`, `capture.npz` digest, `mass.csv`, `pairs.csv`, …) after normalising the temp root, the repo root
  and the run stamp. The model is a tiny random Qwen2.5-VL injected by patching `bb.load_runtime`, so any script
  that loads the model another way fails the test (that is the contract R5–R11 must keep).
- Not pinned (known limits): real-model numerics (R3's parity job covers them), InternVL / Gemma paths of the
  scripts (covered by `tests/test_fastpath.py` / `tests/test_backbones.py` at the `core/` level only).
- `core/attention.py` + `tests/test_attention.py` (drafted ahead for R10, job 344167 green) stay out of this commit.
