# CLAUDE.md — Project operating guide

> Read automatically at the start of every Claude Code session. Keep it **operational**: how to
> work in this repo and on this cluster. Research findings go in `RESULTS.md`, not here.
> **2026-12: the repo was restructured in place** (branch `restructure-2026-12`). Brief and step log,
> with the proof of every step: `outputs/restructure/CAMPAIGN_BRIEF.md`, `outputs/restructure/STATE.md`.
> The code before it is frozen in `legacy/v3/` (`ARCHIVE_MAP.md` there). Working agreement: Claude drafts
> each `core/` / `experiments/` body only after a per-module mini-plan Tal has OK'd; Tal reads every
> diff before it is committed. Nothing in `core/` is implemented unasked.

---

## 1. What this project is

- **Thesis topic:** relieving the **aggregation (over-squashing) bottleneck** in a frozen
  vision-language transformer with GNN-style message passing (message passing ≈ attention).
- **Author:** Tal Gorbunov (MSc). Paper target: ICML 2027; number freeze about 2027-01-03.
- **Backbone:** `Qwen/Qwen2.5-VL-7B-Instruct`, always **frozen + 4-bit nf4**, bf16 compute, `sdpa`.
  Behind the seam in `core/backbones/`: Qwen2.5-VL 3B / 32B, InternVL3.5-8B (probes need `--res lo`:
  one tile per frame), Gemma-3-12B.
- **Benchmarks:** the OFFICIAL MMReD (HF `ef1e43ce/mmred` + Fr0do/mmred renders, native 512 px,
  the paper's prompt verbatim; 24 question types, exact match; train (gates, baselines) on
  seq_len ≤ 16, test on all lengths, 32/64/128 = extrapolation) and **VNBench** (needles inserted in real
  video; the main real-video benchmark since 2026-10-10; planted and uniform sampling, N = 8..128).
  HERBench lite and MINERVA are secondary. The custom park generators are frozen under
  `legacy/v1/datasets/` and are **not a valid dataset for new work**.
- **THE METHOD (current):** (1) **fence** — every frame in its own attention block with a
  per-block position reset, the question visible in the shared prefix (their `--prefix_question`
  order); (2) **gate** — a logistic probe on each block's end-of-frame state (layer 20 on the 7B)
  hides non-evidence frames; (3) **read** — the kept frames are read again, packed, in the
  dataset's official layout by the same frozen model (two-pass). Nothing is trained but the probe.
  LoRA readers, learned carriers, scratchpads, learnmask, gating adapters,
  superquery/ninv/recagg/treefold are RETIRED (reproducible from `legacy/v1/`, `legacy/v2/`).
- **The paper (2026-12):** a mechanism paper (share law, flip test, gate as the instrument). Cells,
  canonical runs and verdicts: `outputs/mechanism/INDEX.md`; log: `outputs/mechanism/STATE.md`.

## 2. Environment setup

```bash
cd /home/tal.gorbunov/projects/Transformer-Optimization
source .venv/bin/activate          # Python 3.11: model stack + the official mmred package + core
```

- ONE environment. `.venv` = Python 3.11 (torch 2.8.0, transformers 4.57.6, bitsandbytes 0.48.2,
  peft 0.17.1, `mmred` editable from `data/mmred_hf/upstream_repo`, `core` editable).
  `.venv39` = the pre-freeze 3.9 interpreter, kept only until legacy anchors are re-verified.
- **Never `pip install` / `conda install` without asking first** (shared env).
- Model weights: `~/.cache/huggingface` (Qwen2.5-VL-7B 16 G; MME/POPE). `HF_HUB_OFFLINE=1` in jobs.

## 3. Cluster & SLURM

**For any submission, monitoring or job diagnosis, use the `sbatch-submit` skill**
(`.claude/skills/sbatch-submit/`): partition/QOS tables, the submit loop (plan → preflight →
dry-run → submit → verify → monitor → collect), `scripts/preflight.sh`, `scripts/verify_submit.sh`,
the wrapper template and the failure decoder all live there.

The non-negotiables, so they are never out of context:
- SLURM, default account, no `--account` line, no `--wrap`.
- Every partition's DefaultTime is 2 h: GPU jobs always get an explicit `--time`.
- **Never put a comma inside a `--export` value** (silent truncation); lists go through files.
- `rtx6k-shared` needs `--exclude=n317`; `a100-public` GPUs are 40 GB; `4h_0g` is CPU-only
  (`--mem` ≤ 16G, cpus ≤ 8); `2h_2g` is 2 GPUs total per user.
- Wrappers live in [sbatch/](sbatch/), one per `experiments/` entrypoint, all sourcing
  `sbatch/lib/common.sh` (`run_logged`, `DRY_RUN=1`, `stage_split`).

### Run conventions

- Every run gets a timestamped dir under `outputs/<group>/<name>/<YYYYMMDD_HHMMSS>*/` with
  `report.txt` (+ config/eval csvs). Smokes → `outputs/_scratch/`.
- **Every `outputs/<group>/` has `INDEX.md` (experiment → canonical run → headline) and, for
  campaigns, `CAMPAIGN_BRIEF.md` + `STATE.md`. All three are git-tracked** — update INDEX.md
  when a run becomes canonical.
- Canonical checkpoints get stable symlinks under [checkpoints/](checkpoints/README.md); the
  README table is the tracked record, the symlinks are local.
- Frozen trees (`outputs_legacy/`, custom `data/mmred_*`) live on `/rg` behind symlinks. Never
  delete; never move cited paths without leaving a symlink.

## 4. Repo layout

```
core/               THE method package: constants · prompt · fence · fastpath · method (the
                    two-pass read) · attention (the photograph) · constrained · metrics · mmred,
                    and two seams: backbones/ (Qwen2.5-VL, InternVL3.5, Gemma-3; runtime.py loads
                    them) and data/ (MMReD, HERBench, MINERVA, VNBench). tests/ pins each on CPU
experiments/        one file per experiment: evaluate, gate_capture / gate_fit / gate_folds,
                    select_frames, probe_attention, probe_hahn, prepare_data / prepare_video; fits
                    and tables (diag_fit, share_law_fit, curve_table, pertask_table,
                    tables/decomposition_table), figs/. Shared: _common.py (the harness),
                    _diag_common.py, _gate_common.py, _table_common.py
sbatch/             wrappers + lib/common.sh (run_logged, dataset_root, stage_split, stage_video,
                    SIDE) + mechanism/ (chain.sbatch runs a cells/ file in one python process;
                    status.sh) + parity*.sbatch (A/B against legacy/v3)
tests/              CPU tests + golden/ (run outputs of a tiny random model, compared byte for
                    byte) — after ANY change to core/: one file directly, the suite through
                    sbatch/tests.sbatch
checkpoints/        README.md (tracked) + local symlinks to canonical adapters
data/               symlinks: mmred_hf -> /rg/shocher_prj/lab_data/mmred (official benchmark);
                    everything else -> /rg/shocher_prj/tal.gorbunov/archive/data/ (legacy only)
outputs/            run dirs (untracked) + tracked INDEX/STATE/CAMPAIGN_BRIEF per group
docs/               paper plan, prior art, framing audits, theory/ (HTML), archive/ (incl.
                    METHOD_2026-07.md = the retired July method)
legacy/             FROZEN. top level = pre-July-2026; v1/ = July–Sept 2026 (carrier era; run with
                    PYTHONPATH=legacy/v1); v2/ = the paper state of 2026-10-20 (trainer, adapters,
                    retired flags); v3/ = the tree before the 2026-12 restructure (campaign
                    submitters, migrate/, retired tables). An ARCHIVE_MAP.md in each
RESULTS.md          append-only research log     CLAUDE.md   this file
```

## 5. How I want you to work in this repo

- **Read before you write.** Read the relevant files (and `RESULTS.md`) and tell me your plan first.
- **No code file is committed before I have gone over it with you.** Code = any `.py`, `.sbatch`, `.sh`
  (anywhere in the repo, wrappers and prototypes included). Leave it uncommitted and walk me through the
  diff first. Everything else (STATE / INDEX / briefs, docs, tables, this file) may be committed without review.
- **Show the plan before spending GPU hours** (what, which partition/QOS, expected cost). Wait for OK.
- **Right-size experiments** — small `--limit`, few epochs first; scale up only to confirm.
- **One change at a time when debugging.**
- **Anchors are law:** each script's docstring names the logged numbers it must reproduce.
  After touching `core/`, run `tests/` (CPU, seconds) before anything else.
- **Prompt fidelity:** the system prompt and question text are the paper's, byte for byte
  (`tests/test_prompt.py`); layouts only move the words. Native resolution; no resize code.
- **Be honest about uncertainty**; flag anything that looks like leakage/contamination
  (train ≤ 16 only; long-N counting cells reported split by answer ≤ 16 / > 16).
- **Verifiability:** any number that might reach the thesis traces to a real run dir.
- **Updating RESULTS.md is an explicit step** — append-only, newest last, only when I say "log this".
- **legacy/ is read-only.** Port with a parity test; never edit.

### Code style (new code, and any line you are already changing)

- **Names say what the thing is.** Full words for anything that outlives ~5 lines or crosses a
  function boundary: `units_by_qid`, not `by_q`; `true_positives`, not `tp`. Single letters only
  for loop indices and for symbols that mirror the docstring's formula (`N`, `k`, `tau`).
- **One statement per line.** No `a = x; b = y`, no `(lambda d: lambda u: ...)(d)`. If it needs
  a trick, it needs a named function.
- **A function does one thing and fits on a screen (~50 lines).** `main()` is orchestration only:
  parse → load → run → write. When you touch a long `main()`, the block you touch moves into a
  named helper; the rest stays.
- **CLI:** `build_parser()` returns the parser; `main()` calls it. Above ~10 flags use
  `add_argument_group`. One flag per line, help string on the same line. The module docstring
  stays the description (`RawDescriptionHelpFormatter`) and is the anchor record: what the
  script does, the numbers it must reproduce, one runnable example.
- **Type hints on every def**, including the return. A tuple with more than two fields that is
  passed around becomes a `@dataclass(frozen=True)` with named fields (`core/` already does this).
- **Constants have names.** A layer index, a threshold, a default delta goes in `core/constants`
  or a module-level `UPPER_CASE` with a one-line comment saying where it comes from.
- **Comments say why, not what.** A gotcha, a citation, a tensor shape. If the code needs a
  comment to say what it does, rename or split it instead.
- **Fail early with a message that names the path.** Check inputs at the top (file exists,
  columns present) instead of letting a KeyError surface 200 lines later.
- **Shared code lives in one place.** Needed by two scripts → `experiments/_<group>_common.py`
  (as `_diag_common.py`) or `core/`; never copy-paste between scripts.
- **Lines ≤ 120 chars.** Wrap, don't scroll.
- **Refactor hygiene.** Never refactor code you were not asked to touch. A requested refactor is
  its own commit, separate from behaviour changes, and `tests/` run afterwards so "zero semantic
  change" is proven, not claimed.

## 6. Long unattended sessions

- For submit → poll → collect loops, run inside `tmux` (`tmux new -s thesis`).

## 7. Things to never do

- Never `pip`/`conda install` into the shared env without asking.
- Never commit a code file (`.py`, `.sbatch`, `.sh`) that Tal has not gone over with you.
- Never delete or edit `legacy/`, `outputs_*`/`output_*` trees, or any data (moves leave symlinks).
- Never submit with unconfirmed SLURM flags or an oversized QOS.
- Never run heavy compute on the login node (copies go through `legacy/v3/sbatch/migrate/`).
- Never put a metric in `RESULTS.md` that isn't backed by a real run.
- Never let a comma-list ride in `sbatch --export` (silent truncation).
- Never train on seq_len > 16 or on non-official data for a headline row.
