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
| R1 | green | (this commit) | `diff -r` of core/ experiments/ sbatch/ tests/ vs legacy/v3/: empty (97 tracked files = 97 copied) |
| R2 | pending | | |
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
