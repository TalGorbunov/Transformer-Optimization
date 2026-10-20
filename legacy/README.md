# legacy/ — frozen snapshot of the pre-refactor repo (2026-07-29)

This directory is the **entire old code world**, moved here wholesale on branch
`serious-refactor` with its internal layout intact:

```
legacy/
├── experiments/    all experiment entrypoints (glstm/ = the pre-port thesis core,
│                   carrier_probes/, carrier_mixing/, distractor/, evidence_only/,
│                   oracle_bounds/, readout/, pipeline/, natural/, arch_battery/,
│                   herbench/, mlvu/, vnbench/, internvl/)
├── evaluations/    helpers (af1_utils, patching_core, sdpa_attention, utils) + eval scripts
│                   (incl. scripts/patch_importence/ — the old de-facto model runtime "gri")
├── models/         model.py (old ModelRuntime; DEFAULT_MODEL_ID is the 32B — known footgun)
├── runners/        all 254 sbatch/sh submit wrappers, every campaign era
├── scripts/        (listed 2026-07-29; the pyc residue was not carried over — no such dir, noted 2026-10-20)
└── scratch_*.py    root one-off analyses (Jun 2026)
```

## Rules

- **Frozen.** Never edit, "fix", or deduplicate anything here — these files are the
  reproducibility record behind `RESULTS.md`. New work happens in the `gnnformer/`
  package + `scripts/` at the repo root.
- **Never delete.** Same policy as `outputs_*/`.

## Running legacy code

Cross-imports (`from experiments.… import …`, `import evaluations.…`) resolve against
this directory, while data/output paths in the scripts are relative to the repo root —
so run from the **repo root** with `legacy/` on `PYTHONPATH`:

```bash
cd /home/tal.gorbunov/projects/Transformer-Optimization
PYTHONPATH=legacy python -u legacy/experiments/glstm/<script>.py …
```

Notes:
- The `.venv` editable install still maps the old top-level `models`/`evaluations`
  paths; `PYTHONPATH=legacy` shadows that correctly.
- Legacy runners (`legacy/runners/*.sbatch`) still reference pre-move paths
  (`experiments/...`); prepend `legacy/` and set `PYTHONPATH` if you ever need to
  resubmit one. The live method has ported wrappers under `slurm/` instead.
- Some scripts compute the repo root from `__file__` (`parents[2]`-style); under
  `legacy/` that resolves to `legacy/` itself — pass explicit `--output`/data args
  if you rerun such a script (or read it first).

## Where things went

- Path translation for **outputs** cited in RESULTS.md: see `../ARCHIVE_MAP.md`.
- Code paths cited in RESULTS.md/STORY.md (`experiments/…`, `evaluations/…`,
  `models/…`, `runners/…`) → same path prefixed with `legacy/`.
- Clean ports of the live method (fencing, carriers, readout, baselines):
  `../gnnformer/` + `../scripts/` (see the root README for the mapping).
- Canonical checkpoints: `../checkpoints/` (stable symlinks).

---

# legacy/v1/ — frozen snapshot of the July–September 2026 code (2026-09-21)

The second freeze. `v1/` holds, unchanged, the `gnnformer` package + `scripts/` + `slurm/` +
`tests/` + `datasets/` + `ARCHIVE_MAP.md` that produced every RESULTS.md entry from
2026-07-30 to 2026-09-21 (fencing, learned carriers, scratchpad, gating, learnmask, superquery,
ninv, recagg, treefold, loramech, sparse, softgate, redux, fixedk, qgate, selfgate). The July
method statement is at `../docs/archive/METHOD_2026-07.md`.

```
legacy/v1/
├── gnnformer/    the package (runtime, fencing, carriers, engine, data, scratchpad, metrics,
│                 mmred_hf, scan_grammar, learnmask, gating, constants)
├── scripts/      every entrypoint, campaign subdirs mirror outputs/<group>/
├── slurm/        the sbatch wrappers + lib/common.sh + lib/roots_*.txt
├── tests/        the v1 CPU tests (mask parity vs the pre-July code, etc.)
├── datasets/     the 7 custom MMRED generators (park renders, balanced pools, corruptions)
└── ARCHIVE_MAP.md
```

## Rules

Same as above: **frozen, never edit, never delete.** New work happens in `core/` +
`experiments/` + `sbatch/` at the repo root, which work ONLY on the official MMReD benchmark.

## Running v1 code

Scripts locate the package via `Path(__file__).parents[k]`, which now resolves to `legacy/v1`,
and use `data/...` / `outputs/...` paths relative to the repo root — so run from the **repo root**
with `legacy/v1` on `PYTHONPATH`:

```bash
cd /home/tal.gorbunov/projects/Transformer-Optimization
PYTHONPATH=legacy/v1 python legacy/v1/scripts/sparse/train_sft_gated.py ...
PYTHONPATH=legacy/v1 python legacy/v1/tests/test_fencing.py          # CPU parity tests
```

- Environment: the pinned model stack is identical in the new 3.11 `.venv`; the exact
  pre-freeze interpreter is `.venv39` (Python 3.9) if a number must be reproduced to the bit.
- The v1 wrappers under `legacy/v1/slurm/` reference `scripts/...` and `slurm/lib/common.sh`
  relative to the repo root; prepend `legacy/v1/` and set `PYTHONPATH` if you resubmit one.
- Custom `data/mmred_*` roots the v1 code reads live in `/rg/shocher_prj/tal.gorbunov/archive/data/`
  (symlinked from `data/` after the 2026-09-21 migration); the official benchmark is in
  `/rg/shocher_prj/share/mmred` (`data/mmred_hf`; the admins renamed `lab_data` → `share` on 2026-10-15).
- `outputs_legacy/` moved to `/rg/shocher_prj/tal.gorbunov/archive/outputs/outputs_legacy`
  (symlink left in place); `checkpoints/` links keep resolving.

---

# legacy/v2/ — frozen snapshot of the September–October 2026 code (2026-10-20)

The third freeze. `v2/` holds, unchanged, the `core/` + `experiments/` + `sbatch/` + `tests/` of git
tag `paper-state-2026-10-20`: the code behind every number on the Four Walls status page (the DIAG,
SCALEUP, UNIT, VNBench and gate-sprint campaigns, 2026-09-22 → 2026-10-20), plus the one-off
`scratch_records/` those campaigns ran from session scratch. The root is this tree with every closed
direction removed (LoRA read, self-gate, unit judge, rank-and-extend, MLP heads, tau / log-N, D2 / D3,
port checks) and the live scripts cleaned; `ARCHIVE_MAP.md` says what lives only here.

```
legacy/v2/
├── core/              the package at the tag (fence, fastpath, prompt, mmred, metrics, model, backbones/, data/)
├── experiments/       every entrypoint at the tag, incl. the retired train / self_gate / unit_judge / diag_table / _port_check
├── sbatch/            the wrappers at the tag (incl. train, diag_d2 / d3 / tier1, migrate/)
├── tests/             the CPU tests at the tag
├── scratch_records/   the gate-sprint one-offs and the VNBench wave submit lines (README.md inside)
└── ARCHIVE_MAP.md     retired entrypoints, retired flags of live scripts, outputs groups, what only runs from here
```

## Rules

Same as above: **frozen, never edit, never delete.** New work happens in `core/` + `experiments/` +
`sbatch/` at the repo root.

## Running v2 code

Every entrypoint inserts its own `parents[1]` (= `legacy/v2`) at the front of `sys.path`, so no
`PYTHONPATH` is needed; `data/…` and `outputs/…` paths are relative to the repo root:

```bash
cd /home/tal.gorbunov/projects/Transformer-Optimization
python legacy/v2/experiments/evaluate.py --two-pass-extend ...     # the retired rank-and-extend read
python legacy/v2/tests/test_fence.py                               # CPU
```

- Environment: the same `.venv` (Python 3.11, torch 2.8.0, transformers 4.57.6, peft 0.17.1).
- The copied `legacy/v2/sbatch/*.sbatch` call `python experiments/…` relative to the repo root and
  would run the LIVE script; copy the wrapper and point it at `legacy/v2/experiments/…` before
  resubmitting.
- Retired outputs groups' run dirs moved to `/rg/shocher_prj/tal.gorbunov/archive/outputs/outputs_v1/`
  on 2026-10-20 (symlinks left in `outputs/<group>/`; `ARCHIVE_MAP.md` §4).
