# MECHANISM campaign brief (Part B) — the mechanism-paper experiment programme

**Branch** `restructure-2026-12`. **Pre-authorised by Tal, 2026-12-08** ("full yes go with the experiments after
it finishes the refactor"): every cell in the table below, including GPU submission, starts as soon as the
restructure steps it depends on are green, with no review gate. Source plan:
`~/.claude/plans/ok-so-i-think-precious-fiddle-of-66047924-c362-4e2e-a6df-4f571371449a.md`. The restructure itself
is `outputs/restructure/CAMPAIGN_BRIEF.md` (Part A, steps R1–R15).

## Why

ICML 2027 (abstract 2027-01-14, paper 2027-01-22, number freeze about 2027-01-03). The paper is a **mechanism /
measurement paper**: the attention share law, a causal test, and the five-reading decomposition (T text-only,
E evidence-only, P plain, O oracle two-pass, G gated two-pass). The gate is an instrument.

The mechanism evidence and the baselines are too narrow today: F2 (share law) and F4 (flip influence) exist for
`char_at_frame` on Qwen-7B only; there is no fine-tuning baseline, no cheap-selector baseline and no bigger-model
baseline on the official data; no seeds or paired intervals. This programme widens the mechanism evidence, adds
the missing baselines, and adds seeds + intervals + the positions-vs-share split. The real-footage clip gate is
out of scope.

## Read first (a cold agent)

1. `CLAUDE.md`; 2. `legacy/v2/ARCHIVE_MAP.md`; 3. the `sbatch-submit` skill; 4. `outputs/restructure/STATE.md`
(which R-steps are green); 5. `outputs/mechanism/STATE.md` (which cells are done; resume from its last entry).

## Dependencies

| cells | need |
|---|---|
| B1 | nothing (runs from `legacy/v2`); submitted in parallel with Part A after its own smoke |
| B2, B3, C1, C2 | R8 (`RowWriter` + `--resume`) |
| M1, M2, M3, M4 | R10 (`core/attention.py`) + R11 (`flip_pair`) |

Schedule guard: if R1–R9 are not green by 2026-12-15, R12–R14 are deferred and Part B starts.

## Cells

GPU-hours are estimates from past jobs (seq8 plain 1,200 rows = 0:23; VNBench gated two-pass 5 N = 6:00;
photograph 5 N × 180 rows = 2:54; hahn one N = 0:36), recalibrated by S0.

| cell | serves | dataset × backbone × N | rows | instrument | GPU-h | band (the pre-stated expectation) | changes the claim if |
|---|---|---|---|---|---|---|---|
| S0 | — | one tiny run per instrument below | 4–10 | all | 3 | every instrument runs end to end | anything fails |
| M1 | law is general | MMReD × Qwen-7B × 8–128, plain + gated, six types incl. `steps_in_room`, `rooms_visited`, `crowd_count` | 20 / type / N | `probe_attention` + `share_law_fit` | 8 | every type family follows the k/N share form (plain evidence share falls with N; gated filler mass 0) | a type family does not follow the k/N share form |
| M2 | not a Qwen artefact | VNBench planted × InternVL3.5 × 8–128 (+ MMReD 8–64) | 20 / task / N | same | 6 | share falls with N; per-frame preference e^s near the 7B's 1.94 | share flat in N, or preference far from 7B's |
| M3 | causal test is general | MMReD generic flips × Qwen-7B × 8–128, arms plain / qfirst / gated | 30 pairs / type / N | `probe_hahn` + `diag_fit alpha` | 8 | counting exponent matches the needle's in sign and size (anchors: plain α 0.43–0.47, qfirst 0.77, gated 0.02) | counting exponent differs in sign or size from the needle's |
| M4 | causal test beyond MMReD | VNBench ablation pairs × Qwen-7B + InternVL × 8–128 | 20 / task / N | same | 8 | influence decays with N on plain; flat under the gate | influence does not decay with N |
| B1 | fine-tuning does not fix it | MMReD plain LoRA (train ≤ 16) × Qwen-7B, 3 seeds, test 8–128 | full test | run from legacy: `legacy/v2/experiments/train.py --no-fence --layout paper`, then v2 `evaluate.py --adapter` | 30–60 | LoRA lifts N ≤ 16 and collapses at N ≥ 32 | LoRA holds at N ≥ 32 → the paper needs a training-alternative section |
| B2 | selection must come from the model's own state | VNBench planted + MMReD 8–128, SigLIP-base top-k (k = \|evidence\|, 4, 8) + Qwen-7B read | full | new `experiments/select_frames.py` writes `qid,kept` → `evaluate --two-pass --arm plain --kept-from` | 10 | SigLIP top-k clearly below G | SigLIP top-k within ~2 points of G |
| B3 | scale does not fix it | VNBench planted + MMReD × Qwen-32B × 8–128, plain | 50 / task; 20 / type | `evaluate --arm plain` | 15 | the 32B also falls with N | the 32B is flat in N |
| C1 | headline rows with intervals | VNBench N=64/128, MMReD seq8/64: T, E, P, O, G | full | `gate_fit` 5-fold by group × 3 fold seeds; paired bootstrap | 25 | G − P interval excludes 0 (stored: VNBench N=64 P 0.717, O 0.877, G 0.866; MMReD seq8 P 0.515, O 0.63, G 0.56) | interval of G − P includes 0 |
| C2 | positions vs share | VNBench N=64/128 + MMReD seq64, oracle kept sets, four position modes | full | `evaluate --kept-from --two-pass-positions …` | 8 | far-question alone does not reproduce the plain loss | far-question alone reproduces the plain loss |

Total about 120–150 GPU-h. Decoding is greedy, so "seeds" means row-sample seeds (subsampled cells), gate folds,
and LoRA seeds; full-split rows get bootstrap intervals over rows, paired for differences.
Second backbone = InternVL3.5 (the batched path accepts it; Gemma is refused in `core/fastpath.py`).
Known unknowns: SigLIP-base-patch16-224 is the only CLIP-family model in the HF cache (anything stronger = ask
Tal); 32B at MMReD N=128 may not fit a 40–48 GB card (report `too_long`, do not chase).

## Working rules

- **Smoke first, then the full cell.** S0 = one tiny run per instrument; a full cell is submitted only after its
  instrument's smoke is green.
- **Stop and report to Tal, instead of continuing, only if**: a refactor proof fails, a smoke fails twice, or a
  cell lands in its "changes the claim if" column.
- Log every job in `outputs/mechanism/STATE.md` before and after (job id, run dir, verdict), and in
  `outputs/mechanism/jobs.tsv`.
- GPU only through the `sbatch-submit` skill: explicit `--time`, no comma inside `--export`, `--exclude=n317` on
  rtx6k, lists through files, dry-run then verify the command line, count free QOS slots before a batch. **No
  GPU-hour cap**; discipline rules only (smoke first, right-sized `--time`).
- Wait on jobs with a background until-loop on `squeue`, never a busy poll. At most 2 subagents, no workflows.
- Run dirs go under `outputs/mechanism/<cell>/...`. Never write inside an existing `outputs/` run dir.
- Campaign submitters live under `sbatch/mechanism/`; anything a paper table or figure needs is tracked under
  `experiments/`; nothing a result depends on lives in `outputs/_scratch/`.
- Never edit `legacy/`. No `pip install` without asking Tal. No `RESULTS.md` entry. No merge to `master`, no
  force-push. No artifact edits. Never rename a csv column or a run-dir tag; add columns only at the end.
- Protocol: official MMReD only, train on seq_len ≤ 16 (B1), test on all lengths; long-N counting cells reported
  split by answer ≤ 16 / > 16; evidence labels never used for a reported model-gate row; every number traces to a
  run dir.

## Done

Every cell has a verdict against its band in STATE.md, a table under `outputs/mechanism/`, and a closing STATE.md
summary: what ran, what each cell found, and what changes for the paper's four contributions. INDEX.md lists the
canonical run per cell.
