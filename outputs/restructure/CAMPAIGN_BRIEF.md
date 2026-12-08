# RESTRUCTURE campaign brief (Part A) — restructure the code base in place

**Branch** `restructure-2026-12` off `0dc2110`. **Authorised by Tal, 2026-12-08**: the agent works autonomously on
the branch, one commit per step, Tal reviews PR-style afterwards. Source plan:
`~/.claude/plans/ok-so-i-think-precious-fiddle-of-66047924-c362-4e2e-a6df-4f571371449a.md` (this brief is
self-contained; the plan is only the provenance). The follow-on experiment programme is
`outputs/mechanism/CAMPAIGN_BRIEF.md` (Part B).

## Why

ICML 2027 (abstract 2027-01-14, paper 2027-01-22, number freeze about 2027-01-03). The paper is a **mechanism /
measurement paper**: the attention share law, a causal test, and the five-reading decomposition (T text-only,
E evidence-only, P plain, O oracle two-pass, G gated two-pass). The gate is an instrument.

The code is harder to extend than it should be: `experiments/evaluate.py` has a 400-line `main()` and writes its
results only at the end; there is no shared run harness (the same resolution / row-selection / model-loading
blocks are pasted into three scripts); and both diagnostics (`probe_attention.py`, `probe_hahn.py`) are
hard-coded to Qwen + MMReD, which is where the paper's evidence is thinnest (one question type, one layer,
one backbone).

State at the start: `0dc2110` is the Oct-20 cleanup (47 files, −2,730 lines) under a misleading message ("added
attention graphing and hahn exps"); it carries out `legacy/v2/ARCHIVE_MAP.md` §2 and leaves no dangling code
reference.

## Read first (a cold agent)

1. `CLAUDE.md` (operating guide; §5 code style applies to every line touched).
2. `legacy/v2/ARCHIVE_MAP.md` (what the previous freeze retired and why).
3. The `sbatch-submit` skill (`.claude/skills/sbatch-submit/SKILL.md`): the submit loop for every job.
4. `outputs/restructure/STATE.md` (what is done; resume from its last entry).
5. The files named in the step you are on.

## Working rules

- **One commit per step**, the step's proof in the commit message and in STATE.md. A STATE.md entry *before* and
  *after* every step and every job (job id, run dir, verdict).
- **A failed proof stops the sequence**: write what failed and why in STATE.md; do not stack a fix on top. Report
  to Tal.
- **Refactor commits carry no behaviour change.** R8, R10 and R11 are the labelled behaviour changes.
- **R15 (docs) is a separate commit left for Tal's explicit review.**
- Never edit `legacy/` (R1 creates `legacy/v3` once). Never write inside an existing `outputs/` run dir.
- No `pip install` without asking Tal. No `RESULTS.md` entry. No merge to `master`, no force-push. No artifact
  edits.
- Never rename a csv column or a run-dir tag; add columns only at the end.
- CPU tests go through `sbatch sbatch/tests.sbatch` (the login node kills python that loads several processors).
- GPU only through the `sbatch-submit` skill and only for the proofs named here (R3, R7, R10, R11): explicit
  `--time`, no comma inside `--export`, `--exclude=n317` on rtx6k, lists through files, dry-run then verify the
  command line, count free QOS slots before a batch. No GPU-hour cap; discipline rules only. Run A/B on the GPU
  type of the stored anchor.
- At most 2 subagents at a time, no workflows (login-node limit). Wait on jobs with a background until-loop on
  `squeue`, never a busy poll.
- New code a paper table or figure needs is tracked under `experiments/`; nothing a result depends on lives in
  `outputs/_scratch/`.
- If the login node reaps the session (4 h idle SSH rule): `claude --continue`, read both STATE.md files and
  continue. Every step is one commit and every run dir is timestamped, so the work resumes from the log.
- **Schedule guard:** if R1–R9 are not green by **2026-12-15**, defer R12–R14 and start Part B (M1–M4 need only
  R10 + R11; B2, B3, C1, C2 need R8; B1 needs nothing).

## What stays as it is

`core/fence.py`, `core/fastpath.py`, `core/prompt.py` (`ARMS`), `core/constants.py`, the `BackboneSpec` registry
and `bb.encode / blocks / slots / fenced_setup / set_resolution`, `Sample` + `DatasetSpec`, `core/data/mcq.py`,
the gate npz contract (`gate_fit --save-gate` → `evaluate --gate-npz`), `gate_fit.py`'s dataset-agnostic shape,
`sbatch/lib/common.sh` `run_logged` / `DRY_RUN`, script invocation (`python experiments/<x>.py`), every csv
column name and run-dir tag.

## Target layout

```
core/constants.py fence.py fastpath.py prompt.py     unchanged
core/backbones/base.py, runtime.py    runtime.py takes ModelRuntime, get_layers, text_config, get_rope_index_fn,
                                      move_to_device from core/model.py (deleted; dependency now points one way)
core/data/base.py       Sample, DatasetSpec (+ resolve_split, with_frame_set, answer_prefix, answer_labels,
                        flip_pair), FlipPair
core/data/mmred.py      adapter + split_by_answer + the flip builders (moved from experiments/_diag_common.py)
core/data/videoqa.py    runtime only          core/data/video_prep.py   annotation parsers, unit_grid, plan_units,
                                                                        negative_centres
core/mmred.py           official rows, gold, evidence, render (duplicate stratified_order deleted)
core/metrics.py         bootstrap_ci, paired_bootstrap, wilson   (dataset-neutral)
core/method.py          THE method API: evaluate.py:89-432 moved verbatim + the functions below
core/attention.py       AttentionRows: backbone-generic answer-row attention
experiments/_common.py  shared harness (argparse groups, split/row resolution, model loading, run dir, RowWriter)
experiments/            evaluate, gate_capture, gate_fit, probe_attention, probe_hahn, select_frames (new),
                        prepare_data, prepare_video, share_law_fit, diag_fit,
                        tables/{decomposition,curve,pertask}_table.py, figs/{share_law,decomposition}_fig.py
legacy/v3/              byte copy of core/ experiments/ sbatch/ tests/ at 0dc2110 + ARCHIVE_MAP.md
```

`core/method.py` (public surface):
```python
def make_reader(runtime, spec, *, readout="generate", max_new=24, hooks=False) -> Reader
def dense_forward(reader, enc, *, mask=None, position_ids=None, capture_layers=()) -> DenseOutput
def scan(reader, sample, keep, *, layout="question-first", capture_layers=(), chunk_tokens=16000) -> ScanResult
def read(reader, sample, geometry=ReadGeometry()) -> ReadResult            # today's two_pass_read
def one_pass(reader, sample, arm, keep, *, fast, chunk_tokens, max_seq_tokens) -> ReadResult
def two_pass(reader, sample, keep, geometry=ReadGeometry(), *, merge_runs=False) -> TwoPassResult
```
`experiments/_common.py`: `add_data_args / add_model_args / add_row_args`, `resolve_data(args) -> DataSelection`,
`resolve_backbone(args)`, `select_rows(...)`, `rows_per_stratum(...)`, `load_model(bspec, args)`, `new_run_dir`,
`write_config` (adds the git sha), `RowWriter(path, resume=False)` (append + flush + fsync per row, `done_qids`).

## Two design choices that make the diagnostics generic

- **Attention photograph on any backbone (`core/attention.py`).** Override `ALL_ATTENTION_FUNCTIONS["sdpa"]` for
  the duration of the forward (transformers `utils/generic.py`; the model looks it up at call time with the
  attention module as first argument — `modeling_qwen2_5_vl.py`, `modeling_gemma3.py`, `modeling_qwen3.py`). Layer
  identity = `id(module)` against `layers[L].self_attn`. Query/key arrive post-rotary; repeat keys by
  `num_key_value_groups`; use the passed `scaling` and the mask the layer actually received. Row weights =
  `softmax(q[:, :, row] · kᵀ · scaling + mask_row)` in float32. This replaces `QKCapture`, `row_attention`,
  `attention_dims` and the Qwen-only refusal in `probe_attention.py`. At install, assert the config uses sdpa and
  every requested layer fired once; otherwise raise naming the backbone.
- **Flip pairs on any dataset (`DatasetSpec.flip_pair(sample, root, rng, work_dir) -> Optional[FlipPair]`).**
  MMReD: move `build_count_pair` / `build_needle_pair` unchanged and add `build_generic_pair` (single-frame
  `with_char_moved` edits; flip = first edit whose recomputed gold changes to an in-vocabulary answer; control =
  an edit that preserves it) so all 24 types are reachable. Video, planted protocol: flip = one evidence frame
  replaced by an unused filler candidate (an **ablation**, `kind="ablate"`), control = filler swapped for filler;
  for retrieval / ordering report ‖Δh‖ and the gold-letter margin drop only. `answer_prefix` / `answer_labels`
  give the answer-row locus per dataset. Keep the hahn rng call order so the three legacy qtypes stay identical.

## Steps (one commit each)

| # | change | proof | stop if |
|---|---|---|---|
| R1 | Copy `core/ experiments/ sbatch/ tests/` → `legacy/v3/`; ARCHIVE_MAP skeleton (note the mislabelled `0dc2110`); create `outputs/restructure/{CAMPAIGN_BRIEF,STATE,INDEX}.md` | `diff -r` empty | any diff |
| R2 | Characterisation tests on untouched code with a tiny random Qwen (the `_tiny()` of `tests/test_fastpath.py`, injected via `bb.load_runtime`): `test_evaluate_golden.py` (plain, dense fenced, fast gated, two-pass oracle, two-pass `--gate-npz`, `--kept-from`, letters), `test_capture_golden.py`, `test_probe_golden.py`; goldens in `tests/golden/` | two runs byte-equal | goldens unstable |
| R3 | `sbatch/parity.sbatch`: `legacy/v3` vs root on one qids file, one job, one GPU; diff `(qid, raw, pred, kept)`. Cells: MMReD seq8 plain (200 qids), VNBench planted N=64 two-pass oracle + gated fold A (150 each), MMReD seq8 two-pass gated (200) | A/A identical; aggregates inside the stored CI | A/A differs → report, switch to a tolerance |
| R4 | Pure move `evaluate.py:89-432` → `core/method.py`; `probe_attention`, `test_readout`, `test_gate_model` import from it | tests + goldens | — |
| R5 | `core/model.py` → `core/backbones/runtime.py`; fix `base.py:20`; temporary re-export shim | tests | — |
| R6 | `experiments/_common.py`; `resolve_split` / `with_frame_set` on the specs replace the `spec.name == "mmred"`, `hasattr(spec,"frame_set")`, `startswith("planted_")` checks; evaluate, gate_capture, probe_attention use it | goldens (config modulo timestamp) | — |
| R7 | Split `evaluate.main`: `build_parser`, `plan_of(args) -> EvalPlan`, `run_row`, one `record_of` that keeps the per-branch column sets, `summarise` | goldens byte-equal; R3 job as A/B | any row differs |
| R8 | **Behaviour change:** `RowWriter` in evaluate + gate_capture, `--resume RUN_DIR`, git sha in config | goldens; new kill-and-resume test | — |
| R9 | The four masked dense forwards go through `method.dense_forward` + `bb.fenced_setup` | capture + probe goldens | — |
| R10 | **Behaviour change:** `core/attention.py`; `probe_attention` switches; delete `QKCapture`, `row_attention`, `attention_dims`, the R5 shim | CPU: vs old `row_attention` to 1e-5 on tiny Qwen, and vs eager `output_attentions` on tiny Qwen / InternVL / Gemma; GPU A/B VNBench planted N=64 plain, 20 rows/task | per-head mass differs > 2e-3 |
| R11 | **Behaviour change:** `FlipPair`, `flip_pair`, `answer_prefix`, `answer_labels`; `probe_hahn` over Samples and the backbone seam; one `ProbeItem` builder | `pairs.csv` golden (three legacy qtypes, rng-identical); unit tests; GPU A/B seq8, 30 pairs | medians outside the replay floor |
| R12 | Deletions: `units()`, `bare_question`, `has_train`, `supports_counterfactual`, `numeric_qtypes`; `video_prep.py` split (`compose_evidence`, `select_offsets`, `UNIT_OFFSETS` stay: they are the live E reading); duplicate `stratified_order`; `split_by_answer` → `data/mmred.py` | tests | — |
| R13 | sbatch: one `dataset_root` in `lib/common.sh` (from `spec.default_root`); `stage_video` takes the frame set; remove campaign submitters, `smoke/`, `migrate/` | `DRY_RUN=1` on every wrapper | — |
| R14 | Tables: remove `figs/four_walls.py`, `evk_*`, `ladder_*`, `unit_table.py` (kept in `legacy/v3`); add `tables/decomposition_table.py --cells <cells.tsv>`; one `newest_run`; `wilson` in `core.metrics` | regenerate `vnbench/.../CURVES.md` byte-equal | — |
| R15 | Docs, as a separate commit for Tal's explicit approval: README, CLAUDE.md header + §1 + §4, pyproject (3.0.0; `peft` → optional `[legacy]`), `core/__init__`, the dead citation at `evaluate.py:45`, sbatch-submit skill, `checkpoints/README.md`, final `legacy/v3/ARCHIVE_MAP.md` | Tal's review | — |

Order rationale: freeze → characterise → pure moves → harness → split `main` → behaviour changes → deletions and
docs.

**Why A/B in one job:** stored anchors cannot be matched row for row (job 159293 reproduced 0.515 in aggregate
with 16 rows flipped: bf16 drift across GPU types), and the eval.csv schema has drifted. Stored runs are an
aggregate check only, compared on `(qid, pred, correct, kept)`.

## Verification (end to end)

1. `sbatch sbatch/tests.sbatch` → every `tests/test_*.py` prints ALL OK, including the three new golden tests,
   the attention parity tests and the kill-and-resume test.
2. `sbatch/parity.sbatch` (R3 cells): root vs `legacy/v3` row-identical in one job; aggregates inside the stored
   intervals (0.515; 0.877 / 0.866; 0.63 / 0.56).
3. R10 / R11 GPU A/B within their tolerances (mass 2e-3; influence medians inside the replay floor).
4. `DRY_RUN=1` on every remaining sbatch wrapper prints a valid command.
5. `tables/curve_table.py` regenerates `outputs/scaleup/vnbench/qwen2.5-vl-7b/CURVES.md` byte-equal from the
   existing run dirs.

## Done

Every row of the steps table has a commit and a proof line in STATE.md. Then (or when its dependencies are green,
whichever is first) Part B runs: `outputs/mechanism/CAMPAIGN_BRIEF.md`.
