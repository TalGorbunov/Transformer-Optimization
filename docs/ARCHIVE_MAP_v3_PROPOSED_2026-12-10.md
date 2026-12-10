# PROPOSED final text of legacy/v3/ARCHIVE_MAP.md (restructure step R15, 2026-12-10)

**Why this file is here and not in `legacy/v3/`.** The campaign rule is "never edit legacy/ (R1 creates legacy/v3
once)", and R15 asks for the final `legacy/v3/ARCHIVE_MAP.md`. The two conflict, so the final text is proposed here.
Tal: say the word and sections 1-3 below replace the three "(filled in at ...)" tables of
`legacy/v3/ARCHIVE_MAP.md`; its header and section 4 stay as R1 wrote them.

## 1. Retired entrypoints (exist only in legacy/v3)

| script | what it did | outputs | removed at step |
|---|---|---|---|
| `experiments/figs/four_walls.py` | built the peer-facing status page (static HTML + inline SVG) from the per-task numbers | the Four Walls page | R14 (`f991ecb`) |
| `experiments/ladder_table.py`, `experiments/figs/ladder_fig.py` | the MMReD two-pass ladder: per-type table with the gate decomposition, and its figure (Wilson intervals) | `outputs/scaleup/mmred/qwen2.5-vl-7b/s4_method/LADDER.{md,png}` | R14 |
| `experiments/evk_table.py`, `experiments/figs/evk_fig.py` | accuracy against the number of frames read (E vs k) | `outputs/scaleup/vnbench/EVK_BY_SIZE_N64.{md,png}` | R14 |
| `experiments/unit_table.py` | the UNIT baseline tables (T / E run dirs per dataset and backbone, docs/UNIT_BASELINE_2026-10-06.md) | `s1u_unit/TABLE*.md` | R14 |
| `sbatch/diag_submit_tier0.sh` | the DIAG waves (D1 / D4 / faithful grid) | jobs in `outputs/diag/jobs.tsv` | R13 (`fa6bc12`) |
| `sbatch/scaleup_submit.sh`, `sbatch/scaleup_submit_native.sh` | the SCALEUP waves (s1 / s2 / s3 per dataset and backbone) | `outputs/scaleup/jobs.tsv` | R13 |
| `sbatch/unit_submit.sh` | the UNIT baseline wave | `outputs/scaleup/<dataset>/<backbone>/s1u_unit/` | R13 |
| `sbatch/mmred_ladder_submit.sh` | the MMReD two-pass ladder (oracle / gated) through `evaluate.sbatch` | `outputs/scaleup/mmred/.../s4_method/` | R13 |
| `sbatch/smoke/smoke_week2.sbatch`, `smoke_week3.sbatch` | chained smokes of the VNBench weeks 2 and 3 | `outputs/_scratch/` | R13 |
| `sbatch/migrate/` (`copy_tree.sbatch`, `tar_split.sbatch`, `submit.sh`, `switch_symlinks.sh`, three manifests) | the 2026-09-21 migration of data and old outputs to /rg | see `data/README.md` | R13 |

The table that replaces the retired ones at the root: `experiments/tables/decomposition_table.py --cells <cells.tsv>`
(readings with intervals, paired differences).

## 2. Retired functions, flags and branches of scripts that stay live at the root

| where in legacy/v3 | name | what it did | step, and what the root has instead |
|---|---|---|---|
| `experiments/_diag_common.py` | `QKCapture`, `row_attention`, `attention_dims` | the Qwen-only attention reader (query / key hooks) behind `probe_attention.py` | R10 (`1c1113d`): `core/attention.py`, any backbone. Per-head masses agree with this reader within 2e-3 at L12 / 16 / 20 / 24; L27 heads 7 and 9 differ by up to 2e-2 (restructure STATE, R10) |
| `core/model.py` | the whole module | loading the frozen backbone, layer / position accessors | R5 (`7cc4a05`): `core/backbones/runtime.py`; the re-export shim went at R10 |
| `experiments/evaluate.py` lines 89-432 | the read functions | dense fenced forward, gate application, two-pass read | R4 (`cb88c20`): moved unchanged to `core/method.py` |
| `experiments/probe_hahn.py` | `build_count_pair`, `build_needle_pair` and the MMReD-only pair loop | flip pairs for three MMReD types | R11 (`fe7a6bf`): `DatasetSpec.flip_pair` (`core/data/mmred_flips.py`, video ablation pairs); the three legacy types are byte-equal |
| `core/data/base.py`, `core/data/videoqa.py` | `DatasetSpec.units()`, `VideoMCQ.units()`, `bare_question`, `has_train`, `supports_counterfactual`, `numeric_qtypes` | spec methods and attributes no live script called | R12 (`4cce6ef`): deleted |
| `core/mmred.py` | `stratified_order` | twin of `core.data.base.stratified_order` | R12: deleted |
| `core/metrics.py` | `split_by_answer` | MMReD's numeric answer-coverage split | R12: moved to `core/data/mmred.py` |
| `core/data/videoqa.py` | the annotation parsers and the unit planner (17 names) | preparation-only code | R12: moved unchanged to `core/data/video_prep.py` |
| `sbatch/lib/common.sh` | `stage_video <root>` | staged the "512" frame set whatever the job read | R13: `stage_video <root> [frame_set]`; `dataset_root` replaces five `case` tables |
| `experiments/figs/ladder_fig.py`, `evk_fig.py` | `wilson` | Wilson interval | R14: `core.metrics.wilson` (same body) |
| `experiments/ladder_table.py`, `unit_table.py`, `curve_table.py`, `share_law_fit.py` | private "newest run" helpers | pick a cell's newest run dir | R14: `experiments/_table_common.newest_run` |

Behaviour changes of the restructure (labelled in their commits): R8 (`RowWriter`, `--resume`, git sha in
`config.json`), R10 (attention reading through `core/attention.py`), R11 (new probe cells: generic MMReD flips,
video ablation pairs). Every other step is a refactor proved byte-equal on the goldens or by an A/B.

## 3. What the root can no longer regenerate (run it from legacy/v3)

| path in a STATE file or on the page | script / flag | status after the restructure |
|---|---|---|
| the Four Walls page | `legacy/v3/experiments/figs/four_walls.py` | v3 only |
| `LADDER.md` / `LADDER.png` (MMReD two-pass ladder) | `legacy/v3/experiments/ladder_table.py`, `figs/ladder_fig.py` | v3 only; the runs themselves are regenerated by the root's `evaluate.py` |
| `EVK_BY_SIZE_N64.{md,png}` | `legacy/v3/experiments/evk_table.py`, `figs/evk_fig.py` | v3 only |
| `s1u_unit/TABLE*.md` | `legacy/v3/experiments/unit_table.py` | v3 only; the T / E runs are regenerated by `sbatch/unit_baseline.sbatch` |
| per-head attention masses of the 2026-10 photographs at L27 | `legacy/v3/experiments/probe_attention.py` (the `QKCapture` reader) | the root agrees within 2e-3 except L27 heads 7 and 9 (up to 2e-2) |
| wave submissions of DIAG / SCALEUP / UNIT / the ladder | `legacy/v3/sbatch/*_submit*.sh` (they call `python experiments/...` relative to the repo root: point them at `legacy/v3/experiments/` first, section 4) | v3 only |
| adapter reads (`--adapter`), LoRA training | `legacy/v2/experiments/evaluate.py`, `train.py` | never in v3 or the root (retired 2026-10-20); the plain-LoRA baseline of the mechanism paper runs them from `legacy/v2` |
