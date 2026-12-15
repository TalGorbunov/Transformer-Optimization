# legacy/v3/ARCHIVE_MAP.md — what was frozen on 2026-12-08, and why

**What v3 is.** A byte-for-byte copy of the tracked files of `core/`, `experiments/`, `sbatch/` and `tests/` at
commit `0dc2110` (branch `cleanup-2026-10-20`), taken with `git archive` before the 2026-12 in-place restructure
(branch `restructure-2026-12`; brief `outputs/restructure/CAMPAIGN_BRIEF.md`, log `outputs/restructure/STATE.md`).
Rules: **frozen, never edit, never delete.**

**The commit message of `0dc2110` is misleading.** It reads "added attention graphing and hahn exps"; it is in fact
the 2026-10-20 cleanup (47 files, −2,730 lines) that carries out `legacy/v2/ARCHIVE_MAP.md` §2: the retired flags
and branches of the live scripts were removed and nothing was added. v3 is therefore `legacy/v2` minus every
closed direction, i.e. the code that regenerates the live rows of the Four Walls page.

**What v3 is for.**
1. The A/B reference of the restructure: `sbatch/parity.sbatch` runs `legacy/v3/experiments/<script>.py` and the
   root's script on the same rows in one job on one GPU (stored anchors cannot be matched row for row: bf16 drift
   across GPU types).
2. The home of everything the restructure removes from the root (§1 and §2 below are filled in as the steps land;
   the final version is written at step R15).

## 1. Retired entrypoints (exist only here)

| script | what it did | outputs | removed at step |
|---|---|---|---|
| (filled in at R12–R14) | | | |

## 2. Retired functions, flags and branches of scripts that stay live at the root

| script here | function / flag | what it did | removed at step |
|---|---|---|---|
| (filled in at R10–R14) | | | |

## 3. What the root can no longer regenerate (run it from here)

| path in a STATE file or on the page | script / flag | status after the restructure |
|---|---|---|
| (filled in at R14) | | |

## 4. Running v3 code

Every entrypoint puts its own `parents[1]` (= `legacy/v3`) first on `sys.path`, so
`python legacy/v3/experiments/evaluate.py …` from the repo root imports `legacy/v3/core` with no `PYTHONPATH`;
`data/…` and `outputs/…` paths resolve against the repo root as before. The copied `sbatch/*.sbatch` call
`python experiments/…` relative to the repo root, so resubmitting one runs the LIVE script: copy the wrapper and
point it at `legacy/v3/experiments/…` first (`sbatch/parity.sbatch` does this for the A/B cells).
