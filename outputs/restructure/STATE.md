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
| R2 | green | `9e4e19b` | goldens (30 evaluate + 6 capture + 9 probe scenarios) byte-equal in two check runs on two nodes (jobs 344193 n308, 344194 n312: 3/3 each); baseline suite 13/13 (job 344090) |
| R3 | green | `382ec4e` | legacy/v3 vs root, one GPU: 4/4 cells IDENTICAL on (qid, raw, pred, kept) (jobs 344050, 344316, a100 n309); side A inside every stored interval |
| R4 | green | `cb88c20` | units 14/14 (344318); evaluate goldens 30/30 (344329); capture + probe goldens 2/2 on the goldens' CPU family (344564, n306) |
| R5 | green | `7cc4a05` | units 14/14 (344331); evaluate goldens 30/30 (344330); capture + probe goldens 2/2 (344565, n306); proofs ran on `draft/r5`, byte-equal to the commit |
| R6 | green | `21606df` | units 16/16 (344344 + 344745 + 344844); evaluate goldens 30/30 (344345); capture + probe goldens 2/2 (344566, n306); `.json` goldens compared by value; proofs on `draft/r6`, byte-equal to the commit |
| R7 | green | `2c5aba9` | units 17/17 (344346 + 344746 + 344845); evaluate goldens 30/30 byte-equal (344347); capture + probe 2/2 (344567, n306); GPU A/B 4/4 cells IDENTICAL to legacy/v3 (344348, 344349) |
| R8 | green | `19c6e5a` | BEHAVIOUR CHANGE. units 17/17 incl. `test_resume` 7 kill-and-resume cases (344350 + 344813 + 344846); goldens regenerated (344814) then checked 3/3 (344815, n306); regeneration diff = 42 `config.json` (new keys only) + 6 new `rows.csv`, every other golden byte-equal; proofs on `draft/r8`, byte-equal to the commit |
| R9 | green | `852aa3b` | one job, one process, n306 (345060): units 17/17 + evaluate goldens 30/30 + capture and probe goldens 2/2, all byte-equal (no golden file changed); new unit test: `dense_forward` == the hooks-based forward bit for bit; proofs on `draft/r9`, byte-equal to the commit |
| R10 | green (labelled behaviour change; GPU rule restated on the direct check, Tal's option 2) | `1c1113d` | CPU 20/20 green, no golden changed (side task of 345489, n313). GPU A/B 345454: `samples.csv` identical; per-head masses within 2e-3 of the legacy reading at L12 / 16 / 20 / 24; L27 h7, h9 differ by up to 2e-2. Direct check 345797 (same 180 rows, four readings in one forward): against the sdpa kernel's own masses, `core.attention` is within 1.3e-4 on all 50,400 deciding values and is the closer reading on 125 of 125 flagged values (median \|b - k\| 8.9e-06, median \|a - k\| 3.3e-03): the legacy float32 re-rotation was the reading that was off |
| R11 | green (labelled behaviour change: new probe cells; the legacy cells are byte-equal) | `fe7a6bf` | one job, 345859 (n309), on the final draft bytes. GPU A/B (`legacy/v3` vs the draft, MMReD seq 8, three legacy types, 30 pairs, four arms, 12 with controls): `pairs.csv` 1,620 rows, `logits.csv` 504, `controls.csv` 1,512, all IDENTICAL byte for byte. CPU suite 21/21 after `GOLDEN_UPDATE=1` for `test_probe_golden`; golden diff = the three legacy hahn `config.json` (new flag keys, same values) + two new scenario dirs (`hahn_generic`, `hahn_video_ablate`); no csv of a legacy scenario changed |
| R12 | green | `4cce6ef` | the whole CPU suite in one process, 24/24, no golden changed, on `draft/r12b` = 5655389 + the 12 files (side task of 349471, n307); working tree byte-equal to the draft on core/ experiments/ tests/ sbatch/lib at the commit; first draft 24/24 (346281) |
| R13 | green (suite 25/25, job 350219) | `fa6bc12` | `DRY_RUN=1` on every wrapper over 52 knob settings, HEAD against the patched tree: 90 command lines identical, the diff is the three intended changes; `sbatch --test-only` accepts all 19 headers; new `tests/test_sbatch_common.py` 6/6; evidence in `outputs/restructure/r13_proof/` |
| R14 | green (suite 25/25, job 350238) | `f991ecb` | the four stored VNBench `CURVES*.md` regenerate byte-equal (HEAD's script and the new one); `share_law_fit` HEAD == new == stored; `vnbench_fig` csv == stored (HEAD failed at import); `test_metrics` green; evidence in `outputs/restructure/r14_proof/` |
| R15 | committed, **waiting for Tal's review** | `dca2d6f` | docs only (two docstrings and a version string in code); Tal's review is the proof |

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

### 2026-12-09 R3 — three of four cells done (job 344050 hit its 4 h wall inside the fourth)
- `vnbench_oracle` (150 rows): A vs B **IDENTICAL**; vs stored 177353: `kept` 150/150, `pred` 149/150, accuracy
  0.853 vs stored 0.860 (inside the interval). `vnbench_gated` (150 rows): A vs B **IDENTICAL**; vs stored 177259:
  `pred`, `correct`, `kept` equal on 150/150.
- `mmred_gated`: side A finished, side B was cut by the wall. Rerun as **job 344316** (`CELLS=mmred_gated`,
  a100-public, 12h_4g, 02:30:00). Its side B is `outputs/restructure/snapshots/e862f2e/` (a `git archive` of the
  committed `core/` + `experiments/`, checked equal to the tree), so the working tree can move on while the GPU
  queue is full (every GPU on every partition busy at 00:20).
- R3's commit waits for that cell.

### 2026-12-09 R4 — move the method block to core/method.py (applied, proofs submitted)
- Before: `e862f2e`. Applied with a script (anchors: `OPTION_LETTERS = ` .. `def main() -> int:`): lines 89–434 of
  `experiments/evaluate.py` moved verbatim to `core/method.py` (375 lines); `evaluate.py` is 491 lines and imports
  the names from `core.method`; `probe_attention.py`, `tests/test_readout.py`, `tests/test_gate_model.py` import
  from `core.method` instead of from the script. `diff` of the moved block against
  `legacy/v3/experiments/evaluate.py:89-434`: empty (two trailing blank lines aside). pyflakes clean.
- Proof jobs (cpu-amd, 4h_0g): **344318** `r4_units` (14 test files incl. `test_attention`), **344319**
  `r4_golden` (the three golden tests, check mode).

### 2026-12-09 working method from R5 on — draft trees, so proofs can queue while the next step is written
- The CPU proof of one step takes 1–1.5 h of wall (almost all of it NFS reads: job 344090 used 2 min of CPU in
  92 min) and the lab-wide CPU QOS (`4h_0g`) runs only ~32 cores at a time (`QOSGrpCpuLimit`). Each step is
  therefore written in its own copy of `core/ experiments/ tests/ sbatch/` under `outputs/restructure/draft/rK/`
  (untracked; `.venv`, `data`, `legacy`, `outputs` symlinked), stacked on the previous step's copy, and its tests
  run there: `sbatch … --export=ALL,REPO_ROOT=<draft>,PYTHONPATH=<draft>,TESTS=… sbatch/tests.sbatch`
  (`sbatch/lib/common.sh` already honours `REPO_ROOT`; `PYTHONPATH` makes `core` resolve to the draft before the
  editable install).
- The order of commits does not change: step K is copied into the working tree and committed only after step
  K−1 is committed and K's proof is green, and the commit message states that the proof ran on a tree whose
  `core/ experiments/ tests/` are byte-equal to the commit (`diff -r` empty). A failed proof still stops the
  sequence; drafts stacked on it are discarded.
- CPU test jobs now ask for 1 core and 8 G (measured MaxRSS < 4 G) so that more of them fit under the shared cap.

### 2026-12-09 R5 — drafted (`outputs/restructure/draft/r5`), proofs queued
- `core/backbones/runtime.py` takes `ModelRuntime`, `get_layers`, `text_config`, `get_rope_index_fn`,
  `move_to_device` verbatim; `core/backbones/base.py` imports them from `.runtime` (the import cycle with
  `core/model.py` is gone); `core/model.py` is a shim: re-exports the five names and keeps the Qwen-named
  `load_runtime` / `special_ids` for `probe_hahn.py`, `tests/test_model.py`, `tests/test_backbones.py`.
  Importers of the five names (evaluate, gate_capture, probe_attention, probe_hahn, `_diag_common`, three tests)
  now import from `core.backbones.runtime`.
- Proof jobs on the draft tree: **344330** `r5_golden`, **344331** `r5_units`.

### 2026-12-09 R6 — drafted (`outputs/restructure/draft/r6`), proofs queued
- `DatasetSpec` gains `frame_set` (None = one set), `resolve_split(split, config=, protocol=, n_frames=, unit=)`,
  `skips_rows(split_name)`, `with_frame_set(frame_set)` (returns a copy: the registry object is no longer
  mutated); `MMReD.resolve_split` handles `--config`; `VideoMCQ.skips_rows` = planted / isolated / evidence.
- `experiments/_common.py`: `add_data_args / add_model_args / add_row_args`, `resolve_data -> DataSelection`,
  `resolve_backbone`, `select_rows` (evaluate's four row budgets) + `rows_of_qtype`, `load_model`,
  `new_run_dir`, `job_tag`, `write_config`. evaluate, gate_capture (now with `build_parser`) and probe_attention
  use it. `RowWriter` and the git sha arrive with R8.
- **Two things a reviewer should know.**
  1. Regrouping the flags changes the ORDER of the keys in `config.json` (it lists `vars(args)`); keys and values
     are unchanged. The golden comparator now compares `.json` files as parsed JSON (key order free, list order
     not); every other file stays byte-compared, and no golden file is touched by R6.
  2. `probe_attention.py` keeps two `spec.name == "mmred"` uses (which row builder, the default qtype) until R11
     gives the specs `answer_prefix` / `answer_labels`; its two "needs --config / --n-frames" checks are gone
     (the spec decides). `rows_per_stratum` (the brief's name for the photograph's stratum quota) is deferred to
     the same step, when the two row builders merge.
- New tests: `tests/test_common.py` (select_rows against a frozen copy of the pre-R6 block on 6 dataset/split
  cases × 8 budgets, resolve_data, frame-set copy, load_model lookup, run dir), plus `resolve_split` /
  `skips_rows` / `with_frame_set` cases in `tests/test_data.py` and `tests/test_data_videoqa.py`.
- Proof jobs on the draft tree: **344332** `r6_quick` (the three new/changed test files), **344333**
  `r6_golden`, **344334** `r6_units`. R4's own proofs: **344318** `r4_units` (running), **344329** `r4_golden`.

### 2026-12-09 tooling — one-process test runner (`ONE_PROCESS=1`)
- `/home` NFS is saturated tonight: `r4_units` spent 21 min inside its first test file with 10 s of CPU and 171 MB
  read. A python start (torch + transformers from `.venv`) is most of a test job's wall time.
- Added `sbatch/lib/run_tests.py` and the knob `ONE_PROCESS=1` on `sbatch/tests.sbatch`: all test files in one
  interpreter, third-party imports paid once. Between files it drops every module that did not come from the
  python environment and restores `sys.path` / `sys.argv` / cwd, so each file imports the repo afresh
  (`tests/test_fence.py` puts `legacy/` first on the path and imports its own `experiments` package). The
  per-file mode stays the default and the reference.
- Cross-check of the runner itself: the R5 unit tests run both ways on the same tree, **344331** `r5_units`
  (per file) and **344343** `r5_units1p` (one process).
- R6 proofs resubmitted in one-process mode (the per-file jobs 344332–344334 were cancelled while pending):
  **344344** `r6_units1p` (16 files incl. `test_common`), **344345** `r6_gold1p`.

### 2026-12-09 R7 — drafted (`outputs/restructure/draft/r7`), proofs queued
- `core/method.py` gains the entry points the row loop did inline: `make_reader`, `scan`, `read` (the former
  `two_pass_read`, renamed as the plan names it), `one_pass`, `two_pass`, `oracle_keep`, `PassResult`, and
  `SkipRow(reason, detail)`: a row a path cannot read raises it, and `reason` is the report's counter
  (`gate_skip` / `layout_skip` / `too_long`). The order of the checks inside each path is the legacy one (dense:
  encode → token bound → oracle labels; batched: oracle labels → forward), so a row that trips two conditions
  lands in the same counter as before.
- `experiments/evaluate.py` (519 lines, longest function 42): `build_parser` (argument groups), `plan_of(args)
  -> EvalPlan`, `config_of`, `rows_of`, `run_row` (kept-from / dense / batched), `record_of` (shared head + the
  path's own columns + `k`, `unit_eff`: the three column sets and their order are unchanged), `run_rows`,
  `summarise` (+ `head_line`, `gate_line`, `accuracy_row`), `write_outputs`, and a 30-line `main`.
- Deviation from the plan's sketch: `one_pass` and `two_pass` both return one `PassResult` dataclass (the plan
  wrote `ReadResult` / `TwoPassResult`); the batched one-pass needs the gate's keep list and the tokens per frame
  for `eval.csv`, which the bare `(text, logits, tokens)` tuple cannot carry.
- New test `tests/test_method.py` (tiny model): plain `one_pass` == `read` of all frames; fenced arms give the
  same answer dense and batched; `two_pass` == `scan` then `read`; gate callable; `merge_runs`; every `SkipRow`
  reason incl. the dense check order; misuse raises `ValueError`.
- CPU proofs (one-process mode, draft tree): **344346** `r7_units1p` (17 files), **344347** `r7_gold1p`.
- GPU A/B (the R3 wrapper, `SIDE_B=outputs/restructure/draft/r7`, a100-public, 12h_4g, 03:30:00 each):
  **344348** `parity_r7m` (`mmred_plain mmred_gated`), **344349** `parity_r7v` (`vnbench_oracle vnbench_gated`).
  Preflight: 12h_4g had 2 free slots; every GPU busy at submit.

### 2026-12-09 R8 — drafted (`outputs/restructure/draft/r8`); BEHAVIOUR CHANGE (labelled)
What changes for a user of the scripts:
- `evaluate.py` writes `eval.csv` row by row (`RowWriter`: append, flush, fsync); `--resume RUN_DIR` (the run's
  own flags, no `--output`) keeps the rows on disk and runs the rest. The resumed files are byte-equal to an
  uninterrupted run's: the loop walks the same samples in the same order, a row on disk is taken from the file,
  and a row that was skipped before the kill is tried (and skipped) again, which rebuilds the skip counters.
  `--resume` refuses a run whose `config.json` differs in any flag, a finished run (`report.txt` exists), and
  rows that are not a prefix of this run's rows. The run dir is now created after the rows are loaded (a bad
  `--qids-file` no longer leaves an empty run dir).
- `gate_capture.py` appends each captured row to `rows.csv` (new file: qid, group, qtype, gold, n_frames,
  evidence, tokens_per_frame) and its slot states to `states.f16`; `capture.npz` is assembled from the two at
  the end (same arrays, same dtypes) and `states.f16` is removed. `--resume RUN_DIR` continues from them.
- `config.json` of evaluate / gate_capture / probe_attention gains `git_sha` and `git_dirty` (tracked files
  under `core/` or `experiments/` differ from HEAD), and `resume`; `--output` is no longer `required` by
  argparse (exactly one of `--output` / `--resume` is, checked by `open_run_dir`).
- No csv column is renamed or reordered; `eval.csv`, `summary.csv`, `report.txt` bytes are unchanged.
Goldens: `config.json` of every evaluate / capture / photograph scenario is regenerated (new keys; the git keys
are masked to `<GIT>`), and the capture scenarios gain `rows.csv`. Every other golden file must stay byte-equal:
that is the check on the regeneration (`diff -r` of `tests/golden` before / after).
New tests: `tests/test_resume.py` (kill after k rows via the per-row function, damage the tail, resume, compare
with an uninterrupted run: 4 evaluate cases, 3 gate_capture cases; wrong flags / finished run / both flags
exit), `RowWriter`, `git_state`, `open_run_dir` cases in `tests/test_common.py`.
- Proof job so far: **344350** `r8_units1p` (17 unit files incl. `test_resume`). The golden regeneration + check
  wait for a free slot of the CPU QOS (cap 10 submitted) and for R7 to be green.

### 2026-12-09 R3 — GREEN
| cell | rows | A vs B (qid, raw, pred, kept) | A vs the stored run | job |
|---|---|---|---|---|
| `mmred_plain` | 200 | IDENTICAL | pred 200/200; 0.435 vs 0.435 [0.365, 0.500] (156676) | 344050 |
| `vnbench_oracle` | 150 | IDENTICAL | pred 149/150, kept 150/150; 0.853 vs 0.860 [0.800, 0.913] (177353) | 344050 |
| `vnbench_gated` | 150 | IDENTICAL | pred, kept 150/150; 0.853 vs 0.853 [0.793, 0.907] (177259) | 344050 |
| `mmred_gated` | 200 | IDENTICAL | pred, kept 200/200; 0.535 vs 0.535 [0.465, 0.610] (231609) | 344316 |
- Run dirs: `outputs/restructure/parity/20261208_202426_344050/` (three cells; the fourth was cut by the 4 h wall)
  and `outputs/restructure/parity/20261209_002222_344316/` (`mmred_gated`; side B = a `git archive` snapshot of
  `e862f2e`, byte-equal to the tree's `core/` + `experiments/`). Both on a100-public n309.
- The instrument is deterministic on one GPU (A/A identical on 700 rows), so R7's A/B can demand row identity.
  The stored anchors also reproduce row for row on three cells; the one differing row of `vnbench_oracle` is
  against a run from another node (bf16 drift), inside the interval.
- Sizing for later A/B jobs: ~35 min per side at tonight's `/home` load; two cells per job fit a 3.5 h wall.

### 2026-12-09 02:30 — capture / probe goldens differ on node n322 (four trees, the same six files)
- R4's unit job **344318**: 14/14 (2 h 02 on n322). R4's golden job **344329** (n322): `test_evaluate_golden`
  30/30, but `test_capture_golden` and `test_probe_golden` FAILED: 4 `capture.npz.digest` files (the sha of the
  float16 states) and `controls.csv` + `pairs.csv` of one flip-probe scenario (values near 1e-8 printed to 6
  digits; e.g. 5.9194e-08 vs 5.0251e-08).
- The same six files, and only those, differ in the golden jobs of the R5, R6 and R7 trees (**344330**,
  **344345**, **344347**), all on n322. R4 and R5 do not touch `gate_capture.py` or `probe_hahn.py` at all, so the
  refactors cannot be the cause. n322 is not the hardware the goldens were written and checked on (written on
  n306 / n307, checked on n308 / n312: a100 nodes, 1.0 TB; n322 is an l40s node, 2.3 TB, also in `cpu-amd`).
  The evaluate goldens, written on n322, passed on n308 / n312 and pass on n322: they hold text and 3-digit
  numbers; the six files hold last-bit-sensitive content.
- **Not counted as green, and not "fixed".** Two discriminating runs are queued (capture + probe goldens only):
  1. control **344563** `ctl_n322`: the committed, untouched code (`git archive 382ec4e`, whose `core/` and
     `experiments/` are byte-equal to `legacy/v3`) on n322 (`--nodelist=n322`). Prediction if this is the
     machine: the same six mismatches.
  2. **344564** `r4_cp`, **344565** `r5_cp`, **344566** `r6_cp`, **344567** `r7_cp`: the four trees with
     `--exclude=n322`. Prediction: all pass.
  If either prediction fails, the sequence stops here.
- `sbatch/lib/run_tests.py` now prints the node and its CPU model at the top of the log.

### 2026-12-09 03:25 — the n322 golden mismatch is the machine: both predictions held
- Control **344563** (committed untouched code, n322): the SAME six files differ, and only those
  (`capture/{mmred_fenced_qfirst_fast,mmred_fenced_qlast_dense,mmred_plain_dense,video_qfirst_dense}/capture.npz.digest`,
  `probe/hahn_gold_set/controls.csv`, `probe/hahn_max_gold/pairs.csv`).
- Off n322 (n306): **344564** R4 tree 2/2, **344565** R5 tree 2/2, **344566** R6 tree 2/2, **344567** R7 tree
  capture passed (probe still running).
- Cause: n306–n313 are AMD EPYC 7742 (Zen 2), n322 is an AMD EPYC 9535 (Zen 4, AVX-512). The float kernels differ
  in the last bit; a sha of float16 states and numbers near 1e-8 printed to six digits see it, text and 3-digit
  numbers do not (all evaluate goldens pass on both).
- **Rule from here on:** capture and probe goldens are checked with `--exclude=n322` (the goldens' CPU family);
  a job that lands on n322 can only vouch for the evaluate goldens. The goldens themselves are not changed.
  Making the two sensitive comparisons tolerance-based would be a change to R2's tests and is left as a question
  for Tal (R15 notes).

### 2026-12-09 — where a test job's time goes (profile job 344568, n322)
- `python -c pass` 1 s, `import numpy` 8 s, **`import torch` 5.5 min, `import transformers` 11 min**;
  `tests/test_data.py` alone 12 s. A python start that reaches transformers costs ~16 min tonight.
- The one-process runner was no faster at first because its own isolation step resolved the path of every loaded
  module (thousands of NFS lstat calls: ~10 min per file). It now compares path strings only. With that fixed the
  imports are paid once per job.

### 2026-12-09 R4 — GREEN
- Units: job **344318** 14/14 (per-file mode, n322). Goldens: `test_evaluate_golden` 30/30 (job **344329**,
  n322), `test_capture_golden` + `test_probe_golden` 2/2 (job **344564**, n306).

### 2026-12-09 R5 — GREEN
- `outputs/restructure/draft/r5/{core,experiments,tests}` copied into the working tree; `diff -r` against the
  draft: empty. Units: job **344331** 14/14 (per-file mode). Goldens: evaluate 30/30 (job **344330**, n322),
  capture + probe 2/2 (job **344565**, n306).

### 2026-12-09 03:26 R7 — GPU A/B done: 4/4 cells IDENTICAL (legacy/v3 vs `draft/r7`, a100 n307)
| cell | rows | A vs B (qid, raw, pred, kept) | accuracy A = B | job |
|---|---|---|---|---|
| `mmred_plain` | 200 | IDENTICAL | 0.435 | 344348 |
| `mmred_gated` | 200 | IDENTICAL | 0.535 | 344348 |
| `vnbench_oracle` | 150 | IDENTICAL | 0.853 | 344349 |
| `vnbench_gated` | 150 | IDENTICAL | 0.853 | 344349 |
Run dirs `outputs/restructure/parity/20261209_011918_344348/`, `…/20261209_011917_344349/`. Side B also carries
R5 and R6 (the draft is stacked on them). CPU side of R7 so far: evaluate goldens 30/30 (344347), capture golden
passed (344567, n306), `test_method` passed (344746); the probe golden and six unit files are still running.

### 2026-12-09 04:25 R6 — GREEN
- `draft/r6` copied into the working tree; `diff -r` of `core/ experiments/ tests/` against the draft: empty.
- Units, one-process mode, 16 files, all passed, over three jobs because of the runner's two defects (now fixed):
  **344344** (attention, backbones, data, data_videoqa, diag_common, diag_fit, fastpath, fence, gate_model, metrics,
  mmred; then the 2 h wall), **344745** (model, prompt; then the runner's namespace crash), **344844** (prompt,
  readout, common).
- Goldens: evaluate 30/30 (**344345**, n322), capture + probe 2/2 (**344566**, n306). No golden file changed;
  `config.json` / `meta.json` / `auc.json` are compared as parsed JSON.
- Runner check: with the isolation fix a test file costs seconds after the first import (344813: `test_method`
  12 s, `test_model` 11 s); the per-file reference **344331** and the one-process jobs agree on every file both ran.

### 2026-12-09 04:28 R7 — GREEN
- `draft/r7` copied into the working tree; `diff -r` against the draft: empty.
- Units 17/17 (one-process mode): **344346** (attention … metrics, then the 2 h wall), **344746** (`test_method`,
  common, metrics, mmred, model, prompt; then the runner's namespace crash), **344845** (prompt, readout).
- Goldens: evaluate 30/30, every `eval.csv` / `summary.csv` / `report.txt` byte-equal (**344347**); capture +
  probe 2/2 (**344567**, n306). No golden file changed.
- GPU A/B (R3's wrapper, side B = `draft/r7`): 4/4 cells IDENTICAL on (qid, raw, pred, kept), 700 rows
  (**344348**, **344349**; table above).

### 2026-12-09 04:35 R8 — units green, goldens regenerated; the check run is queued
- Units 17/17 on `draft/r8`: **344350** (attention, backbones, common, data, data_videoqa, diag_common, diag_fit,
  fastpath, fence, gate_model; then the wall), **344813** (`test_resume` 7 kill-and-resume cases, method, metrics,
  mmred, model, prompt), **344846** (prompt, readout).
- Golden regeneration **344814** (`GOLDEN_UPDATE=1`, n30x): compared with the goldens before it,
  - 42 `config.json` (30 evaluate, 6 capture, 6 photograph) = the old keys and values + `git_sha`, `git_dirty`
    (masked `<GIT>`) and `resume: null`; the 3 flip-probe configs are unchanged (that script writes its own);
  - 6 new `capture/*/rows.csv`;
  - nothing else: every `eval.csv`, `summary.csv`, `report.txt`, `capture.npz.digest`, `mass.csv`, … is
    byte-equal. In particular the row-by-row capture store rebuilds the same arrays bit for bit.
  (Three `meta.json` came back with another key order, equal by value; their old bytes were put back.)
- Check run **344815** (`--exclude=n322`, after 344814) is pending on node availability; R8 commits when it passes.

### 2026-12-09 04:50 R9 — drafted (`outputs/restructure/draft/r9`), proof queued
- `core/method.py::dense_forward(reader, enc, *, mask=None, position_ids=None, capture_layers=()) -> DenseOutput`
  (last-position logits + captured module states) is now the one masked dense forward: it drops the prompt's own
  attention mask and restricts the sdpa backend only when a mask is given, and registers its capture hooks for
  the call. `first_logits_dense / first_logits_fenced` (evaluate's letter readout), `gate_capture.dense_states`,
  `probe_attention` and `probe_hahn.capture` call it; `probe_attention` and `probe_hahn` take mask + positions
  from `bb.fenced_setup` instead of building them by hand; `gate_capture`'s batched branch is `method.scan`.
- New test in `tests/test_method.py`: `dense_forward` equals the FenceHooks-based forward of
  `tests/test_fastpath.py::_dense` bit for bit (logits and slot states, three layout / gate cases), equals a bare
  `model(**enc)` without a mask, refuses a mask without hooks, and leaves no hook on the model.
- Proof job **345060** `r9_all` (one process, `--exclude=n322`): 17 unit files + the three golden tests.
- R8's check run **344815** is still pending: the a100 nodes of `cpu-amd` are held for higher-priority partitions.

### 2026-12-09 06:50 R8 — GREEN (behaviour change, labelled)
- Check run **344815** (n306, EPYC 7742): `test_evaluate_golden`, `test_capture_golden`, `test_probe_golden` 3/3
  against the goldens that 344814 regenerated. With 344350 + 344813 + 344846 (units 17/17) that closes R8.
  (344813's exit status is FAILED because of the runner crash after `test_prompt` that tooling commit `c92cbc8`
  fixed; the files it lost ran in 344846.)
- Copied `draft/r8` into the working tree (`diff -r` of core/ experiments/ tests/ empty) and committed.
- Part B: B2, B3, C1, C2 are unblocked from this commit on.

### 2026-12-09 06:55 R9 — GREEN
- **345060** `r9_all` (n306, EPYC 7742, 00:30:30): 20/20 files — the 17 unit files (incl. `test_resume` and the new
  `test_dense_forward_is_the_inline_forward`) and the three golden tests. The capture and probe goldens are R9's
  stated proof: the four masked dense forwards now go through `method.dense_forward` and write the same bytes.
- Copied `draft/r9` into the working tree (`diff -r` empty) and committed. R1–R9 are green on 2026-12-09: the
  schedule guard (2026-12-15) does not fire.

### 2026-12-09 07:12 R10 — drafted (`outputs/restructure/draft/r10`); BEHAVIOUR CHANGE (labelled); proofs queued
What changes for a user of the scripts:
- `probe_attention.py` reads each answer row's attention weights through `core/attention.py::AttentionRows` (the
  tensors the sdpa kernel itself receives: rotary-embedded q · k × scaling + the mask the layer got) instead of
  `QKCapture` + `row_attention` (q_proj / k_proj hooks + Qwen's M-RoPE re-applied in float32). The Qwen-only
  refusal is gone: the photograph runs on every backbone whose decoder reaches the sdpa registry entry (InternVL3.5,
  Gemma 3; pinned on tiny models by `tests/test_attention.py`). On Qwen the masses move by the bf16 rounding of the
  rotated projections (expected ~1e-3 and below; the stop rule is a per-head mass differing by more than 2e-3).
- Deleted: `experiments/_diag_common.py::QKCapture / row_attention / attention_dims` (a frozen copy stays in
  `tests/test_attention.py` as the parity reference, and in `legacy/v3`), and the R5 shim `core/model.py`:
  `probe_hahn.py` loads through `bb.load_runtime(spec)` and takes its ids from `bb.special_ids(spec, ...)`;
  `tests/test_model.py` and `tests/test_backbones.py` read the default backbone's ids from the spec.
- In `probe_attention.main` the per-layer block that was touched moved into `write_masses`; the capture is a
  `with AttentionRows(...)` block (the registry entry is restored on any exit). No csv column changes.
Proofs:
- CPU **345452** `r10_all` (one process, `--exclude=n322`, tree = `draft/r10`): the 17 unit files (`test_attention`:
  AttentionRows vs the frozen legacy recomputation to 1e-5 on tiny Qwen, vs eager `output_attentions` on tiny
  Qwen / InternVL / Gemma) + the three golden tests. The six photograph goldens are the open question: if a
  `mass.csv` moves in its sixth decimal they are regenerated and the numeric difference is reported.
- GPU A/B **345454** `r10_parity` (new `sbatch/parity_attention.sbatch` + `sbatch/lib/attention_diff.py`; a100,
  `12h_4g`, 03:00:00): `legacy/v3` vs `draft/r10`, VNBench planted N=64, plain, 20 rows per task (180 rows),
  one job, one GPU; `samples.csv` must be equal row for row and every per-head mass within 2e-3.

### 2026-12-09 07:29 R10 CPU proof moved; R11 drafted (`outputs/restructure/draft/r11`)
- `cpu-amd` is starved in daytime (lowest priority tier: 54 jobs pending, none running, the oldest five hours).
  **345452** `r10_all` was cancelled before it started. The same suite now runs as the side task of GPU job
  **345489** (`sbatch/mechanism/chain.sbatch` knob `SIDE`, tree = `draft/r10`, `-p a100-public` = the goldens'
  CPU family; log `logs/s0_select-345489.side.out`). The GPU A/B **345454** has been running on n311 since 07:13.
- **R11 draft** (BEHAVIOUR CHANGE, labelled; stacked on `draft/r10`):
  - `core/data/base.py`: `FlipPair`; `DatasetSpec.answer_prefix / probe_qtypes / answer_labels / stratum /
    flip_pair`. `core/prompt.py`: `ANSWER_PREFIX` (used by `answer_target`).
  - `core/data/mmred_flips.py` (new): `build_count_pair` and `build_needle_pair` moved unchanged from
    `experiments/_diag_common.py`, the new `build_generic_pair` (every other qtype: the first single-character
    move, in a seeded order, whose recomputed gold is another answer of the vocabulary; control = a move that
    keeps it, in the same frame when one exists), the answer vocabularies, the member rendering.
  - `core/data/videoqa.py`: `flip_pair` on planted rows is an ablation (one evidence frame gives way to the
    unused filler nearest in time; control = a filler replaced the same way); `answer_labels` = option letters.
  - `experiments/probe_hahn.py`: over Samples and the backbone seam (`--dataset --backbone`, the dataset's
    pair, `bb.encode / blocks / slots`), `main` split into functions; `--gold-set / --max-gold` act on the
    dataset's stratum. `experiments/probe_attention.py`: one item builder (`_diag_common.probe_item`),
    `_common.rows_per_stratum`, no dataset named. Skip counters `no_evidence_rule` / `no_evidence_label` are
    one counter `no_evidence` (no stored golden shows either).
  - Tests: `tests/test_flip_pairs.py` (new), `tests/test_diag_common.py` (pair builders at their new home, the
    generic pair on the fixture rows), two new golden scenarios (`hahn_generic`, `hahn_video_ablate`).
  - First check run = side task of GPU job **345491** (tree = `draft/r11`, `-p a100-public`). Expected in check
    mode: the three legacy flip scenarios differ in `config.json` only (new flags), the two new scenarios have no
    golden yet; `pairs.csv`, `logits.csv`, `controls.csv`, `report.txt` of the legacy scenarios and all six
    photograph scenarios must be byte-equal. Then a regeneration run, then a second check run.
- GPU A/B for R11 submitted ahead of the CPU run: **job 345499** `r11_parity` (new `sbatch/parity_hahn.sbatch` +
  `sbatch/lib/hahn_diff.py`; `-p a100-public --qos=2h_2g --time=02:00:00`): `legacy/v3` vs `draft/r11`, MMReD
  seq_len_8 test, the three legacy qtypes, 30 pairs each, four arms, 12 pairs with controls; the three csv files
  must be equal byte for byte (fallback = the plan's rule: every median inside its replay floor).

### 2026-12-09 08:17 R10 — STOPPED: the GPU A/B is outside its tolerance in two heads of the last layer. Sequence halted, reported to Tal
**What passed.**
- CPU suite on `draft/r10` (side task of GPU job 345489, n313, EPYC 7742): 20/20 files; `tests/test_attention.py`
  (AttentionRows vs the frozen legacy recomputation to 1e-5, vs eager weights on tiny Qwen / InternVL / Gemma) and
  all nine probe goldens byte-equal. No golden file changed: on the float32 test model the two ways of reading a
  row agree to the printed digit.
- GPU A/B **345454** (n311, A100, 01:02:33; run dir `outputs/restructure/parity_attention/20261209_071401_345454/`,
  `PARITY.md`): `legacy/v3` vs `draft/r10`, VNBench planted N=64, plain, 180 rows. `samples.csv` IDENTICAL (the
  forward is the same; margins and first-token predictions did not move).

**What failed.** The plan's stop rule for R10 is "per-head mass differs > 2e-3". Per (row, layer, head), 25,200 values:

| layer | max abs(A − B) evid | nonevid | other | values over 2e-3 |
|---|---|---|---|---|
| L12 | 3.0e-4 | 8.2e-4 | 8.2e-4 | 0 of 5,040 |
| L16 | 3.9e-4 | 1.0e-3 | 1.0e-3 | 0 |
| L20 (the share-law layer) | 1.9e-4 | 1.5e-3 | 1.6e-3 | 0 |
| L24 | 7.3e-4 | 7.9e-4 | 8.0e-4 | 0 |
| L27 (last layer) | 5.7e-3 | 1.8e-2 | 2.0e-2 | **139** |

Every one of the 139 is head 7 (85 rows) or head 9 (54 rows) of L27. There the new reading puts 1–2 points less
mass on the filler frames and more on the rest of the prompt (worst row: nonevid 0.0915 -> 0.0731, other 0.9022 ->
0.9221). The head-mean share per (row, layer), which is what `share_law_fit.py` fits, differs by at most 6.6e-4
at any layer; the mean signed difference over all values is about 1e-6.

**Why (located, not yet proven).** Both readings start from the same bf16 projections. Side A (QKCapture +
row_attention) re-applies the M-RoPE rotation to float32 copies; side B (AttentionRows) takes the tensors the
kernel itself receives, which the model rotated in bf16. A difference confined to two heads of the last layer
with otherwise ~1e-4 agreement fits heads whose logits are large enough for the bf16 rounding of the rotated
vectors to move the softmax; it does not look like a wrong index, mask or scaling (those would show at every
layer and in the CPU tests). Which of the two is closer to the weights the model actually applies is not settled
by this job: the model's own kernel also multiplies in bf16. A direct check exists (compare each reading's
weights with the L27 attention output the model really produced, on these two heads) and has not been run.

**What I did not do.** R10 is not committed. No tolerance was changed and no fix was stacked. R11 (`draft/r11`) is
built on `draft/r10` and stays a draft; its GPU A/B (345499, flip probe, no attention rows involved) was already
running and is left to finish as evidence. M1–M4 stay blocked.

**For Tal to decide.**
1. Accept R10 with the rule restated as "within 2e-3 at the layers the paper reads (L12–L24); L27 h7 / h9 documented
   as precision-sensitive" (the share-law quantities agree to 7e-4), or
2. first run the direct check on L27 h7 / h9 (one short GPU job) and keep whichever reading matches the model's
   own attention output, or
3. keep the legacy recomputation for Qwen and use AttentionRows only where there is no alternative (InternVL, Gemma).

### 2026-12-09 08:40 R11 draft — its GPU A/B came back IDENTICAL (recorded; R11 stays a draft behind R10)
- **345499** `r11_parity` (n308, A100, 01:05:29; `outputs/restructure/parity_hahn/20261209_073401_345499/PARITY.md`):
  `legacy/v3` vs `draft/r11`, MMReD seq_len_8 test, steps_in_room / char_at_frame / n_char_at_frame, 30 pairs
  each, four arms, 12 pairs with controls: `pairs.csv` (1,620 rows), `logits.csv` (504) and `controls.csv` (1,512)
  are equal byte for byte. The moved pair builders draw the same pairs and the generic probe gives the same numbers.
- First CPU check of `draft/r11` (side task of 345491, n312): 18 of 21 files passed. `test_probe_golden` reported
  the legacy flip scenarios' `config.json` (new flags and git keys) and the two new scenarios without goldens, as
  expected; the runner echoes only a test's last 40 lines, so the regeneration diff has still to confirm that no
  other legacy file moved. `test_diag_common` and `test_flip_pairs` failed on one assumption of mine: `who_spend`
  (a strict argmax over per-frame counts) has no single-move flip, since one move changes one count by one and can
  only tie the leader. The tests now pin that as a property; the generic pair does not reach argmax qtypes.
- Not done, held with R10: the second pass on `probe_hahn.main` (one row = one function), the golden
  regeneration and check, the final proofs on the final bytes.

### 2026-12-09 10:37 Tal's decision on R10: option 2 (direct check first)
- Tal: "option 2, and yes submit the held jobs". R10 stays uncommitted until the check is read.
- The check (one GPU job, one forward per row, so no run-to-run difference enters): at the answer row of the same
  180 VNBench rows (planted N=64, plain), four readings of the same attention row per layer and head:
  A = the legacy recomputation (q_proj / k_proj hooks, rotation redone in float32); B = `core.attention` (the
  kernel's own rotated tensors, dot product in float32); E = the eager formula on the kernel's tensors (dot product
  in the model's bf16, softmax in float32: what `output_attentions` would return); K = the sdpa kernel itself,
  called a second time with the values replaced by group indicators, so its output IS the mass per group.
- Rule, stated before the run: K is the reference (it is the model's own arithmetic). On the (row, head, group)
  values where A and B differ by more than 2e-3: B is accepted if it is at least as close to K as A is (median
  |B - K| <= median |A - K|); if A is closer, R10 is not accepted as written and goes back to Tal. The size of
  |E - K| and of K's own bf16 resolution is reported next to it, so a gap that is inside the model's own rounding
  is named as such.
- 10:42 check tooling written (uncommitted until its smoke is green): `sbatch/lib/attention_reference.py` (GPU; the
  four readings in one forward), `sbatch/lib/attention_reference_summary.py` (CPU; the rule; tested on a synthetic
  table), `sbatch/parity_attention_reference.sbatch`. Dry-run read.
- **Smoke: job 345791** `attn_ref_s0` (a100-public, 2h_2g, 01:00:00, LIMIT=1 = 9 rows) ->
  `outputs/_scratch/attention_reference_s0/`. Command line verified. Green = it runs end to end and, where a and b
  agree, k agrees with them (that is the test that the indicator call reads what it should).
- 10:47 **Smoke 345791 GREEN** (COMPLETED 0:02:48, n312; 9 rows; no captured call carried a mask, so the kernel ran its
  mask-free backend as in the photograph). Where a and b agree, k sits within 6.0e-05 of b on every value, so the
  indicator call reads what it should. 11 flagged values (L27 h7: 8, h9: 3): median |a - k| 3.8e-03, median
  |b - k| 6.8e-06, b closer on 11/11. The eager reading e is not finite at L27 h10 and h13 (two saturated heads,
  all mass on one key in a, b and k) and is far from k at L27 h7 (0.24 against 0.196): a bf16 dot product does
  not resolve these heads' scores. The summary now reports e's non-finite values instead of printing nan.
- **Full check: job 345797** `attn_reference` (a100-public, 2h_2g, 01:30:00, LIMIT=20 = 180 rows, the A/B's rows) ->
  `outputs/restructure/attention_reference/<stamp>_345797/`. Command line verified.

### 2026-12-09 11:01 R10 — GREEN after the direct check (job 345797); committed
- **Job 345797** `attn_reference` COMPLETED 0:13:13 on n306; `outputs/restructure/attention_reference/20261209_104656_345797/`
  (`REFERENCE.md`, `reference.csv`: 180 rows x 5 layers x 28 heads x 3 groups). Code: `97225cf` (the tree before R10).
- No captured call carried a mask, so the kernel ran its mask-free backend, as in the photograph.

  | layer | max \|a - b\| | over 2e-3 | max \|a - k\| | max \|b - k\| |
  |---|---|---|---|---|
  | L12 | 8.2e-04 | 0 | 7.6e-04 | 9.5e-05 |
  | L16 | 1.0e-03 | 0 | 1.1e-03 | 1.0e-04 |
  | L20 | 1.5e-03 | 0 | 1.5e-03 | 1.3e-04 |
  | L24 | 7.9e-04 | 0 | 7.9e-04 | 9.6e-05 |
  | L27 | 1.8e-02 | 125 | 1.8e-02 | 1.0e-04 |

  a = legacy, b = `core.attention`, k = the sdpa kernel (evid and nonevid masses, 10,080 values per layer).
- Flagged values (a and b apart by more than 2e-3): 125, all at L27 (h7: 83, h9: 42; the A/B's 3 evid + 122 nonevid).
  Median |a - k| 3.3e-03, median |b - k| 8.9e-06; b is the closer reading on 125 of 125.
  **Verdict by the rule written before the run: B ACCEPTED.**
- What it says: `core.attention` reads the kernel's attention to 1e-4 at every layer and head. The legacy reading
  redid the rotation on float32 copies, i.e. on tensors the kernel never saw; in two heads of the last layer whose
  scores are large, that moves up to 2 points of mass between fillers and the rest of the prompt. Old L27
  per-head photographs of h7 / h9 carry that error; L12–L24 and every head-mean (<= 6.6e-4) do not. The share law
  is read at L20.
- Side observation, not used for the verdict: the eager formula (dot product in bf16) is not finite at L27 h10 and
  h13 (saturated heads: all mass on one key in a, b and k) and is up to 0.10 from the kernel at L27. So
  `attn_implementation="eager"` in bf16 would not be a usable reference for this layer either.
- R10's GPU rule as restated: masses within 2e-3 of the legacy reading at L12–L24 (holds), and within 2e-3 of the
  kernel at every layer (holds, 1.3e-4). Committed as the labelled behaviour change (hash in the table).
- Next: R11 (draft patched with the second pass; goldens to regenerate; CPU suite and GPU A/B on the final bytes).

### 2026-12-09 11:06 R11 — final proofs submitted (job 345859)
- `draft/r11` now carries the second pass (`MMReD.stratum` reads `NUMERIC_QTYPES`; the argmax note in
  `mmred_flips.py`; `probe_hahn`: `Tally`, `run_sample`, `main` at 50 lines). pyflakes clean, lines <= 120.
- **Job 345859** `r11_final` (a100-public, 24h_1g, 03:00:00): `sbatch/parity_hahn.sbatch` with SIDE_B = the draft
  (the GPU A/B on the final bytes: MMReD seq 8, three legacy types, 30 pairs, four arms) and, as its side task on
  the same node (the goldens' CPU family), first `GOLDEN_UPDATE=1` for `test_probe_golden`, then the whole CPU suite
  of the draft. Green = PARITY IDENTICAL (or medians inside the replay floor), suite 21/21, and the golden diff
  against the working tree = the three legacy hahn `config.json` + the two new scenario dirs, nothing else.

### 2026-12-09 11:55 R11 — GREEN (job 345859); committed
- **Job 345859** `r11_final` COMPLETED 0:46:21 on n309.
  GPU A/B `outputs/restructure/parity_hahn/20261209_110609_345859/PARITY.md`: IDENTICAL (pairs 1,620 rows, logits
  504, controls 1,512). Side task: golden regeneration 1/1, then TESTS PASSED 21/21.
- Golden diff against the tree before R11: `hahn_all_arms`, `hahn_gold_set`, `hahn_max_gold` `config.json` (the
  shared data / backbone / row flags now appear as keys; `seed`, `model`, `cond` keep their values) and the new
  dirs `hahn_generic`, `hahn_video_ablate`. No pairs / logits / controls / report file of a legacy scenario moved.
- What R11 is: the flip pair and the answer row are the dataset's (`DatasetSpec.flip_pair`, `answer_labels`,
  `answer_prefix`, `stratum`); `probe_hahn.py` and `probe_attention.py` no longer ask "is this MMReD". New
  cells this opens: generic single-move flips on the other MMReD types (not the strict-argmax types, which have no
  single-move flip) and frame-ablation pairs on the planted video datasets.
- Applied as the change set r10 -> r11 (10 source files, 3 test files, the goldens); the Part B files in the tree
  are untouched. M1–M4 are unblocked (R10 + R11 green).
- The whole suite on the tree as committed (R11 + Part B + the constrained readout that follows) runs as a side
  task of the next GPU job.

### 2026-12-09 12:38 R12 — drafted (`outputs/restructure/draft/r12`, built from HEAD); proof queued
- Refactor, no behaviour change. What the draft does:
  - `core/data/videoqa.py` keeps the run-time side (724 -> 549 lines); the annotation parsers (`parse_hms`,
    `parse_range`, `parse_herbench_evidence`, `parse_minerva_evidence`, `parse_vnbench_evidence`), the task-string
    maps (`HERBENCH_CODE`, `MINERVA_CODE`) and the unit planner (`unit_grid`, `negative_centres`, `plan_units`
    with their constants) move, bodies unchanged (by line range), to the new `core/data/video_prep.py`. The cut was
    computed from the file: these 17 names are reached only from preparation code. `compose_evidence`,
    `select_offsets`, `UNIT_OFFSETS` stay (the live E reading), as the plan says.
  - Deleted: `DatasetSpec.units()` and `VideoMCQ.units()`, `bare_question` (base + three video specs),
    `has_train`, `supports_counterfactual`, `numeric_qtypes`, and `core.mmred.stratified_order` (the twin of
    `core.data.base.stratified_order`, which no script used since R11).
  - `split_by_answer` moves from `core/metrics.py` to `core/data/mmred.py` (its only caller); `core.metrics` is
    dataset-neutral (`bootstrap_ci`).
  - Importers: `experiments/prepare_video.py`, `tests/_golden.py`, `tests/test_data_videoqa.py`.
  - Tests: the parity test against the deleted twin becomes a pin of the order itself (the first 12 qids of the toy
    rows for seeds 0 and 7, computed with the algorithm before the deletion); the `units()` assertions read the
    same facts from `units.json` through `units_info` + `select_offsets`; `test_split_by_answer` moves to
    `tests/test_data.py`.
  - pyflakes clean on every touched file (two unused imports the move left were dropped).
- **Proof: job 346281** `r12_tests` (cpu-amd, 4h_0g, 03:00:00, --exclude=n322 for the goldens' CPU family): the whole
  CPU suite of the draft (24 files, one process). cpu-amd starves in daytime; it is expected to run tonight.
- Not committed before the running Part B chains finish: they import `core/` from the working tree command by
  command, and R12 changes modules they have loaded.

### 2026-12-10 04:00 R12 — proof job green on the draft; not committed
- **346281 `r12_tests`: COMPLETED (0:14:36, n307), `TESTS PASSED 24/24  FAILED: none`** on the draft tree
  `outputs/restructure/draft/r12` (log `logs/r12_tests-346281.out`).
- Not committed, for two reasons:
  1. Part B is stopped for Tal's word on M2 (mechanism STATE, 2026-12-09 22:30); a stop covers Part A too.
  2. The draft was built before `80fd6cb` (probes `--res`). The two change sets touch disjoint files, but R12
     changes `tests/_golden.py` and `80fd6cb` changed the probe goldens' `config.json`, so the suite has not run on
     the combination. Before the commit: rebuild the draft on HEAD, run the suite again (cpu-amd at night, or as
     SIDE on a GPU job), commit only with no chain running.

### 2026-12-10 11:30 R12 — draft rebuilt on HEAD (`draft/r12b`); proof riding on job 349471
- `outputs/restructure/draft/r12b` = `git archive HEAD` (5655389) + the 12 files of the R12 change set copied from
  `draft/r12` (1 new: `core/data/video_prep.py`; 11 modified). None of the 12 changed between the first draft's
  base (1574c70) and HEAD; `diff -rq` of core/ experiments/ tests/ sbatch/ against the working tree lists exactly
  those 12 (plus the new cell file `m2_internvl_layers.txt`, which is in the working tree only).
- **Proof:** the whole CPU suite of `draft/r12b` in one process, as the SIDE task of job 349471
  (`m2_internvl_layers`, a100-public = the goldens' CPU family); output `logs/m2_internvl_layers-349471.side.out`.
- Commit rule unchanged: only with the suite green and no chain running that started before the commit.

### 2026-12-10 12:30 R12 — proof green on the rebuilt draft; the commit waits for a quiet window
- **SIDE task of job 349471 (n307, EPYC 7742): `TESTS PASSED 24/24  FAILED: none`** on `draft/r12b` = HEAD
  (5655389) + the 12 R12 files (log `logs/m2_internvl_layers-349471.side.out`).
- Not committed yet: chain job 349480 `m3_N128_unfenced` started at 11:36 and reads the working tree (estimate
  5-8 h). R12 is committed when it has ended and no other chain is running (346253 `m3_N128` is pending on the
  H200; if it starts first, R12 waits for it as well).

### 2026-12-10 15:15 R12 — committed (`4cce6ef`)
- Quiet window: 349480 `m3_N128_unfenced` ended at 15:02 (CHAIN PASSED 1/1); no chain job running (346253 pending;
  the running jobs are the B1 trainers and evaluations, which import `legacy/v2`).
- Before the copy: the three commits between the draft's base (5655389) and HEAD touch only STATE files and two cell
  files (`git diff --stat`); `diff -rq` of core/ experiments/ tests/ sbatch/lib between `draft/r12b` and the
  working tree listed exactly the 12 R12 files. After the copy the same `diff -rq` is empty.
- Refactor, no behaviour change; proof as in the 12:30 entry (suite 24/24 on `draft/r12b`).
- 346253 `m3_N128`, if it starts, runs the R12 tree: the same code the suite passed on.
- Next: R13 (sbatch cleanup; `DRY_RUN=1` on every wrapper), then R14, R15. Schedule guard: R1-R9 were green on
  2026-12-09 (R9 = `852aa3b`), so R12-R14 are not deferred.

### 2026-12-10 15:25 R13 — sbatch cleanup, committed (`fa6bc12`)
- Before: `a4f36a0`. Draft `outputs/restructure/draft/r13` (= `git archive a4f36a0` + the patch
  `outputs/restructure/r13_proof/r13_patch.py`, exact asserted string replacements).
- What changed:
  - `sbatch/lib/common.sh`: `dataset_root <dataset>` (one table for five wrappers' `case` lines; its source is
    `DatasetSpec.default_root`, pinned by the new test; a shell table because a python start costs minutes on a
    loaded /home and staging needs the root first). `stage_video <root> [frame_set]` stages the tarballs of the
    frame set the job reads (it staged the "512" set whatever the job read; latent, every caller ran with
    `STAGE_DATA=0`). `run_logged` creates nothing under `DRY_RUN=1`.
  - Wrappers: the roots go through `dataset_root`; `tests.sbatch` and `diag_cpu.sbatch` honour `DRY_RUN=1`;
    `--nodes=1` in every header; the five CPU wrappers on `cpu-amd`; `tests.sbatch` 3 h; the two B1 wrappers on
    `l40s-public,a100-public` (no resume; n321 is preemptible, mechanism STATE 15:15).
  - Removed (byte-equal copies stay in `legacy/v3/sbatch/`; none changed since R1): `diag_submit_tier0.sh`,
    `mmred_ladder_submit.sh`, `scaleup_submit.sh`, `scaleup_submit_native.sh`, `unit_submit.sh`, `smoke/`,
    `migrate/`. The untracked marker `sbatch/migrate/manifest_outputs_v1.submitted` stays on disk.
- Proof:
  - `r13_proof/r13_dryruns.sh`: `DRY_RUN=1 STAGE=0` on every wrapper over 52 knob settings, `python` replaced by a
    stub, on HEAD's wrappers (`r13_dry_before.txt`) and the patched ones (`r13_dry_after.txt`). 90 assembled command
    lines identical. The whole diff: (1) `gate_capture DATASET=vnbench`, `probe_attention DATASET=vnbench4`,
    `unit_baseline DATASET=vnbench4` assemble instead of "unknown DATASET"; (2) `tests` / `diag_cpu` print a dry-run
    line; (3) the dry-runs created 200 directories before and none after (`parity.sbatch`'s own `mkdir` aside).
  - `sbatch --test-only` on all 19 wrappers: accepted. On HEAD the CPU wrappers are refused (cli_filter) and
    `evaluate.sbatch` fails to allocate.
  - `tests/test_sbatch_common.py` (new, 0.7 s): ALL OK, 6 tests; two mutations (a wrong root in the table; the old
    staged folders) each fail it.
  - `bash -n` on every wrapper. No chain job was running at the commit (346253 pending).
- Confirmation queued: **job 350219 `r13_tests`**, the whole CPU suite (25 files, one process) of `draft/r13`
  (byte-equal to the commit on sbatch/ tests/ core/ experiments/), submitted with no partition / QOS / time flag
  on the command line (`sbatch --exclude=n322 --export=ALL,ONE_PROCESS=1,PYTHONPATH=<draft> sbatch/tests.sbatch`),
  so it also exercises the new header. cpu-amd, expected to run tonight; log
  `outputs/restructure/draft/r13/logs/r13_tests-350219.out`.
- Left for R15 (docs still naming removed files): `CLAUDE.md` §4 and §7 (`sbatch/migrate/`), the sbatch-submit
  skill (smoke_week3, unit_submit, mmred_ladder_submit, diag_submit_tier0, migrate; the `scontrol update` advice;
  owner-node preemption), `data/README.md` lines 52-54, `.gitignore` line 52.
- Next: R14 (tables).

### 2026-12-10 15:40 R14 — tables, committed (`f991ecb`)
- Before: `f4aee6c`. Draft `outputs/restructure/draft/r14` (= `git archive f4aee6c` + `r14_proof/r14_patch.py`).
- What changed:
  - Removed (byte-equal in `legacy/v3/experiments/`, no importer): `figs/four_walls.py`, `figs/evk_fig.py`,
    `figs/ladder_fig.py`, `evk_table.py`, `ladder_table.py`, `unit_table.py`.
  - `experiments/_table_common.py` (new, standard library only, so table scripts do not import torch):
    `newest_run(cell, holding, pattern)`. Callers: `curve_table.newest_evals`, `share_law_fit.newest_mass_csv`,
    `figs/vnbench_fig.py`. Left as it is: `pertask_table.newest_per_parent` (it collapses the matches of a glob the
    caller wrote; a different input) and `decomposition_table.finished_run` (exactly one finished run, else an
    error).
  - Found on the way: `figs/vnbench_fig.py` failed at import on HEAD (`newest_eval` no longer exists in
    `curve_table`; the same in `legacy/v3`). Repaired with `newest_run`.
  - `core/metrics.py`: `wilson(k, n, z)`, the body of its two former copies; `tests/test_metrics.py` pins five
    values computed with the legacy function (and z = 1, and n = 0).
  - `tables/decomposition_table.py --cells` was already added in Part B (`89a797b`).
- Proof (all on the login node, seconds each; files in `outputs/restructure/r14_proof/`):
  - `curve_table.py`: `qwen2.5-vl-7b/CURVES.md` (6 cells), `gemma-3-12b/CURVES.md` (2), `internvl3.5-8b/CURVES.md`
    (2), `internvl3.5-8b/CURVES_LETTERS.md` (4): stored == HEAD's output == the new output, byte for byte.
    `s3_model/GATED_MODEL.md` (fold globs): HEAD == new (the stored file is older than its newest runs).
  - `share_law_fit.py`: M2 one-tile root (modules 15 / 21 / 26 / 31 / 35, gated 16 / 64): HEAD == new == stored
    `m2/SHARE_LAW_vnbench_reslo.md`; default Qwen root: HEAD == new.
  - `vnbench_fig.py` into a scratch dir: `F_vnbench_collapse.csv` (67 points) == the stored csv.
  - `tests/test_metrics.py`: ALL OK. No chain job running at the commit.
- Confirmation queued: **job 350238 `r14_tests`** (whole CPU suite of `draft/r14`, cpu-amd, the wrapper's own
  header; log `outputs/restructure/draft/r14/logs/r14_tests-350238.out`). 350219 `r13_tests` is still pending too.
- Left for R15: `README.md` / `CLAUDE.md` §4 name `figs/` and the removed tables.
- Next: R15 (docs), a separate commit that waits for Tal's review. R1-R14 are done.

### 2026-12-10 16:00 R15 — docs, committed as its own commit (`dca2d6f`), waiting for Tal's review
- Before: `14c90e8`. Patch: exact, all-or-nothing string replacements (scratch `r15_patch.py`) + two whole files.
- Files: `README.md` (rewritten), `CLAUDE.md` (header, §1, §4; and one path in §7), `pyproject.toml` (3.0.0; peft to
  the `[legacy]` extra; nothing installed or removed), `core/__init__.py` (module list, `__version__` 3.0.0, read by
  nothing), `experiments/evaluate.py` (the anchor line cited `docs/FOUR_WALLS_2026-10-20.md`, which never existed in
  the repo; it now names `legacy/v3/experiments/figs/four_walls.py`), the sbatch-submit skill (`SKILL.md`,
  `preflight.sh` message, wrapper template), `checkpoints/README.md` (a 2026-12 note on top), `data/README.md`
  (migrate paths).
- **Not done as written, on purpose:** the final `legacy/v3/ARCHIVE_MAP.md`. The campaign rule "never edit legacy/"
  overrides the step list, so the final sections 1-3 are in `docs/ARCHIVE_MAP_v3_PROPOSED_2026-12-10.md`; they go
  into `legacy/v3/` only on Tal's word.
- Checks: `py_compile` on the two python files; `bash -n` on the skill scripts; `preflight.sh` runs; no test or
  golden mentions the changed docstring or the old version string.
- Not touched: `.gitignore` (Tal's uncommitted `sandbox/` rule; its line 52 still names `sbatch/migrate/*.submitted`,
  and that untracked marker file is still on disk).
- **Part A is complete: R1-R14 green, R15 waiting for review.** Open confirmations: 350219 (`r13_tests`) and 350238
  (`r14_tests`), the whole CPU suite on the R13 and R14 trees, pending on cpu-amd.

### 2026-12-11 01:20 — suite confirmations of R13 and R14: 25/25 both
- **350219 `r13_tests`** (tree `draft/r13` = `a4f36a0` + R13): COMPLETED 0:0, 12:58 on n306, ended 2026-12-11 00:46;
  `TESTS PASSED 25/25  FAILED: none` (`outputs/restructure/draft/r13/logs/r13_tests-350219.out`).
- **350238 `r14_tests`** (tree `draft/r14` = `f4aee6c` + R14): COMPLETED 0:0, 12:20 on n306, ended 00:59;
  `TESTS PASSED 25/25  FAILED: none` (`outputs/restructure/draft/r14/logs/r14_tests-350238.out`).
- Both confirmed in `sacct` (a false "finished" notice for 350219 came at 17:33 on 2026-12-10 during a scheduler
  outage; see the mechanism STATE, 17:45). R1-R14 are green with the full suite; R15 waits for Tal's review.
