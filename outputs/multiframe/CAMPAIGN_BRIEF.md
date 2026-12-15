# MULTIFRAME campaign brief — group OK'd by Tal 2026-12-15; GPU cells L1-L4 not yet authorised

**Branch** `restructure-2026-12`. Tal, 2026-12-15: "yes new group". Stage 0 (stored runs, CPU) is running. No GPU
cell is submitted until Tal OKs it; every new script gets its own mini-plan first. Log:
`outputs/multiframe/STATE.md`. Background: `outputs/mechanism/INDEX.md`.

## Why

Tal, 2026-12-15: the paper's story is multi-frame reasoning in general, not counting. Longer video hurts every
question (dilution), it hurts questions that need several frames more, and the standard fixes do not repair those
the way they repair a single-needle question. The paper must show the failure with a causal test and explain it.

What is missing today: the causal evidence for the multi-frame failure is on two counting types only
(`steps_in_room`, `crowd_count`), read from the first answer token of the one-pass gated read, 10-30 pairs a cell.
Comparison, ordering and "for every frame" questions were never tested this way.

## Question classes (by how many frames the answer depends on)

| class | MMReD types | VNBench | HERBench |
|---|---|---|---|
| A. one frame | 7 positional (`char_at_frame`, `room_at_frame`, `char_on_char_at_frame`, `n_char_at_frame`, `n_empty`, `first_app`, `final_app`) | retrieval (1 needle) | — |
| B. several relevant frames, one decides | 8 first / last types (`first_at_room`, `last_at_room`, `*_on_char_first_app`, `*_on_char_final_app`) | — | — |
| C. several frames, all decide: count | `steps_in_room`, `crowd_count`, `rooms_visited` | counting (1-6 needles) | AC |
| D. several frames, all decide: not a count | compare: `who_spend`, `crowded_room`, `where_spend`, `spend_alone`, `spend_together`; every frame: `room_empty` | ordering (4 needles) | TSO |

Class D is what makes the story more than counting. `rooms_visited`, `where_spend`, `spend_alone`, `spend_together`
and `room_empty` are whole-video types (every frame is evidence), so selection cannot help them by construction.

## Claims, each with its test

| # | claim | evidence today | new cell |
|---|---|---|---|
| 1 | The fall with video length is larger in classes B-D than in class A | per-type ladders (MMReD), by-needle tables (VNBench), D1 (HERBench) — never tabulated by class | S1 |
| 2 | Selection removes the part caused by irrelevant frames in every class | O rows: MMReD class A flat, VNBench flat, HERBench TSO / AC flat | S1 |
| 3 | With no irrelevant frame in view, accuracy still falls as the answer depends on more frames | count axis (class C); first / last by set size (class B: 0.99 / 0.87 / 0.81 / 0.74 at 1 / 2 / 3 / 4 frames) | L1 |
| 4 | Class B fails by dilution among relevant frames: showing only the deciding frame repairs it | E2 (0.47 -> 0.98 at N = 128) | L1 (within question) |
| 5 | Classes C / D fail differently: the answer stops responding to added evidence | flip answers, `steps_in_room`: 0 -> 1 changes 19 / 19, later frames 2 / 64 | L1, L3 |
| 6 | Each evidence frame alone is read correctly; the loss is in combining | `steps_in_room` at one frame 18 / 18 | L1 (singles) |
| 7 | Fine-tuning (every frame, or evidence only) and a larger model move the level or the wall and leave the fall | B1, B3, E1 (8 ep), E3 (running) — by N, not by frames needed | L2 |
| 8 | Why: one frame's share and influence fall with the number of evidence frames in every class; classes A / B need one frame to win, C / D need the total | M1 (share), M3 (influence falls as count^-0.66) on counting types | L3, L4 |

## Cells

Stage 0 reads stored runs (CPU, no GPU). Stage 1 is new GPU work; estimates from past jobs (1,200 seq-8 reads =
0:23; flip probe, 5 types x 3 lengths = 2:49).

| cell | what | rows | GPU-h | band (expected) | changes the claim if |
|---|---|---|---|---|---|
| S1 | class table: plain / oracle / gate / 8-ep LoRA / 32B, N = 8..128, classes A-D, three datasets | stored | 0 | plain fall larger in B-D than in A on each dataset; oracle flat in A | the fall is not larger in B-D on VNBench or HERBench (claim 1 becomes MMReD-only) |
| S2 | accuracy against the number of evidence frames shown, per class and reader (COUNT_AXIS extended to every multi-evidence type) | stored | 0 | every class falls with the number; C / D fall fastest | class D does not fall (the failure is counting-specific) |
| S3 | flip answers for the other stored pairs (`first_at_room`, `rooms_visited`, VNBench ablation pairs if their answers were stored) | stored | 0 | — (descriptive) | — |
| L1 | **evidence ladder**, frozen 7B, the method's packed read: each multi-evidence test question is asked on its first j evidence frames only, j = 1, 2, 3, 4, 6, 8; the gold is recomputed for the sub-video (`core.mmred.recompute_answer`, checked on all 24 types). Plus singles: each of the first four evidence frames alone | MMReD seq 16 + 32 test, 17 types x 50 rows x 2 lengths x up to 6 subsets, about 11 k short reads | 4 | j = 1 at least 0.9 where the reader can do the type; class B at least 0.8 at j = 3; classes C / D at most 0.3 at j = 3; singles at least 0.9; answer changes on at most 0.2 of the steps j -> j + 1 that change the gold (C / D) | (a) C / D within 0.1 of B at j = 3-4; (b) singles below 0.7 (a perception failure, not combining); (c) class D stays high while C falls (counting-specific) |
| L2 | the same ladder with other readers: 8-ep LoRA (seed 0), 32B (constrained readout), the evidence-only LoRA of E3 | same kept files | 16 | each reader moves the j at which C / D break; none is flat to j = 8 | a reader is flat to j = 8 in C and D (then the fix exists and the story changes) |
| L3 | flip probe, plain + gated arms, on class B and the whole-video types (generic one-move flips), N = 8, 16, 32 | 30 pairs / type / N, about 10 types | 6 | gated influence falls with the number of evidence frames in every class; answer changes when the gold changes in B, not in C | influence does not fall with the number in B |
| L4 | attention photograph on the ladder prompts: one evidence frame's share at the answer position against j, by class | 20 rows / type / j | 3 | share about 1 / j in every class (the share law with no fillers) | share differs by class (then share alone could explain C / D) |

Total new GPU: about 30 hours. Order: S1-S3 (for the 2026-12-16 meeting) -> L1 smoke -> L1 -> report -> L2, L3, L4.

Limits known before running:
- The flip probe cannot build a pair for a strict-argmax type (`who_spend`, `where_spend`, `crowded_room`): one
  character move ties the leader, never replaces it (`core/data/mmred_flips.py`). Class D's compare types are
  covered by the ladder only.
- A ladder row is a sub-video of an official row with a recomputed gold: a diagnostic, never a benchmark number.
  Subsets whose gold is undefined (a tie) are dropped and counted.
- No two official rows share a video (checked on seq 16 / 32 test), so "the same frames, a question that needs one
  against a question that needs all" exists only across types, not within a video.
- Real video: VNBench counting works behind the gate up to 4 needles (0.85-0.94) and breaks at 5-6; a VNBench
  ladder needs the reduced count among the answer options (not checked). Real-video evidence for classes C / D is
  the stored by-needle tables and HERBench TSO / AC until Tal decides otherwise.
- Frozen 7B `crowd_count` is wrong at 0 and 1 evidence frames too: that type's frozen failure is not aggregation.
  Every ladder type is reported only where its j = 1 row passes.

## Code (each needs a mini-plan before it is written)

- Ladder kept-file builder and scorer: prototypes under `outputs/multiframe/ladder/` (as `e2_rules/build_rule_kept.py`);
  reads go through the existing `experiments/evaluate.py --two-pass --arm plain --kept-from` (frozen) and
  `sbatch/mechanism/e1_lora_reread.sbatch` (adapters). No change to `core/` or `experiments/`.
- L3 uses `experiments/probe_hahn.py` as it is. L4: whether `experiments/probe_attention.py` can read a kept set is
  not checked yet; if not, L4 is the gated arm on full rows, binned by evidence count.

## Working rules (the MECHANISM rules, unchanged)

- Never edit `legacy/`. Never write inside an existing `outputs/` run dir. No `pip install` without asking. No
  `RESULTS.md` entry. No merge to `master`, no force-push. No artifact edits.
- GPU only through the `sbatch-submit` skill: explicit `--time`, no comma inside `--export`, `--exclude=n317` on
  rtx6k, dry-run then verify the command line, count free QOS slots before a batch. No GPU-hour cap.
- Never rename a csv column or a run-dir tag; add columns only at the end. At most 2 subagents, no workflows. Wait on
  jobs with a background until-loop on `squeue`.
- Smoke first, then the full cell. Log every step and every job (job id, run dir, verdict) in STATE before and after.
- Stop and report to Tal, instead of continuing, only if: a smoke fails twice, or a cell lands in its "changes the
  claim if" column.
- Nothing here enters the method. A finding that could is put to Tal as a decision first.

## Decisions for Tal

1. The ladder (L1) as the main causal test: official renders and question text, sub-videos, recomputed golds.
2. Whole-video types in the ladder as class D (their "first j frames" is simply a shorter video).
3. Readers for L2, and whether L2 waits for the L1 verdict.
4. A new group `outputs/multiframe/`, or these cells as extensions under `outputs/mechanism/`.
