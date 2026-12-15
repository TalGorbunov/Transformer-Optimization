# RESULTS — what the paper can say (DRAFT 2026-12-12, for Tal's review)

> Draft of a rebuilt `RESULTS.md`. Nothing here replaces the current file until Tal says so. Proposal: the current
> `RESULTS.md` (78 entries, June to September 2026, retired methods and the old custom data) moves unchanged to
> `docs/archive/RESULTS_2026-06_to_2026-09.md`, and this file takes its place.
> Updated 2026-12-14: cell B1 (the 8-epoch LoRA runs) is in; section 4 carries its verdict. No cell is open.

## How to read this file

- Every number comes from a run folder on disk. Each section names the table file; the table names its runs.
- Model: `Qwen2.5-VL-7B`, frozen, 4-bit, unless a row says otherwise.
- Data: the official MMReD test splits (24 question types, 50 rows per type per length, exact match) and VNBench
  (9 tasks, 150 videos per task, multiple choice). `N` is the number of frames the model is given.
- The five readings of one question:

| reading | what the model sees |
|---|---|
| T | the question, no frames |
| E | only the evidence frames |
| P | plain: every frame, the benchmark's own prompt |
| O | oracle: a first pass marks the true evidence frames, a second pass reads only those |
| G | gate: the same, with the frames chosen by a logistic probe on layer 20 (the method) |

The method is: each frame in its own attention block (fence), a probe that keeps the evidence frames (gate), and a
second read of the kept frames by the same frozen model. Only the probe is trained.

## 1. The problem: accuracy falls with the number of frames

| dataset | reading | N = 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| VNBench, 7B | P | 0.84 | | | 0.72 | 0.69 |
| VNBench, 32B (450 rows) | P | 0.864 | 0.853 | 0.813 | 0.811 | 0.758 |
| VNBench, 7B on the same 450 rows | P | 0.836 | 0.804 | 0.769 | 0.733 | 0.660 |
| MMReD, 7B, 24 types | P | 0.515 | 0.415 | 0.348 | 0.285 | 0.220 |
| MMReD, 32B, constrained readout (480 rows) | P | 0.665 | | | | 0.344 |

- The evidence frames alone are read well at every N (VNBench E = 0.88), so the loss is not perception.
- A model four times larger falls too. On VNBench it removes about 40 % of the 7B's drop.

Tables: `outputs/mechanism/c1/DECOMPOSITION.md`, `outputs/mechanism/b3/SCALE_vnbench_vs_7B.md`,
`outputs/mechanism/b3/SCALE_mmred_constrained.md`, `outputs/scaleup/mmred/qwen2.5-vl-7b/s4_method/LADDER.md`.

## 2. The mechanism: an evidence frame's share of attention and its influence fall with N

**Share law (cells M1, M2).** The attention mass on the k evidence frames follows
k e^s / (k e^s + N - k): a fixed preference e^s for an evidence frame, diluted by the N - k other frames.

| where | preference e^s |
|---|---|
| MMReD, 7B, needle type | 1.79 |
| MMReD, 7B, counting types | 0.99 to 1.18 |
| VNBench, 7B, layer 20 | 1.94 |
| VNBench, InternVL3.5-8B (36 modules) | at most 1.33 |
| MMReD, InternVL3.5-8B | 2.4 to 2.5 |

- The form of the law holds on both backbones and both datasets. The constant depends on backbone and dataset.
- When every frame is evidence (`rooms_visited`), one frame's mass falls as N^-0.92.
- Behind the gate the hidden frames receive zero mass at every N.

**Flip test (cell M3, MMReD) and ablation test (cell M4, VNBench).** Change one evidence frame and measure how far
the answer state moves. The median movement falls as N^-alpha.

| MMReD type, layer 20, N = 8..128 | plain alpha | gated alpha |
|---|---|---|
| `char_at_frame` (one evidence frame) | 0.62 | 0.02 [-0.02, 0.06] |
| `steps_in_room` (count) | 0.98 | 0.66 |
| `crowd_count` (count) | 0.67 | 0.58 |
| `rooms_visited` (every frame is evidence) | 0.42 | 0.33 |
| `first_at_room` | 0.47 | 0.49 |

- With N and the count fitted together, the gated exponent in N is -0.04 (`steps_in_room`) and -0.07
  (`crowd_count`): the gate removes the dependence on N, and what remains is a decay in the count (0.66, 0.71).
- VNBench, 7B: plain alpha is above zero on 9 of 9 tasks (0.02 to 0.31; largest on ordering and counting); gated
  alpha is within 0.08 of zero on all nine. InternVL3.5-8B: plain above zero on 8 of 9.
- Caveat: on the MMReD counting types without the gate, an answer-changing edit moves the state only 1.0 to 1.6
  times as far as an answer-keeping edit (3 to 5 times on the needle type). Those plain counting exponents measure
  sensitivity to any change in a frame, not only to the evidence.

Tables: `outputs/mechanism/m1/SHARE_LAW_<type>.md`, `outputs/mechanism/m2/PREFERENCE_vnbench_all_modules.md`,
`outputs/mechanism/m3/ALPHA_N8-128_gated.md`, `outputs/mechanism/m4/ALPHA_qwen.md`,
`outputs/mechanism/m4/ALPHA_internvl_reslo.md`.

## 3. The causal test: hide the other frames and the fall with N goes away

**All tasks (cell C1; intervals in the table file, every difference excludes zero).**

| cell | P | G | O | G - P |
|---|---|---|---|---|
| VNBench N = 64 | 0.717 | 0.868 | 0.879 | +0.151 |
| VNBench N = 128 | 0.688 | 0.880 | 0.891 | +0.192 |
| MMReD N = 8 | 0.515 | 0.560 | 0.634 | +0.045 |
| MMReD N = 64 | 0.285 | 0.447 | 0.512 | +0.162 |

**VNBench by task at N = 128** (the multi-frame tasks carry the gain).

| task | P | G | E (needle frames only) |
|---|---|---|---|
| retrieval: `ret_edit1` / `ret_insert1` / `ret_insert2` | 1.00 / 0.99 / 0.85 | 1.00 / 0.98 / 0.91 | 1.00 / 0.99 / 0.95 |
| ordering: `ord_edit1` / `ord_insert1` / `ord_insert2` | 0.84 / 0.68 / 0.48 | 0.99 / 0.99 / 0.96 | 0.99 / 0.99 / 0.99 |
| counting: `cnt_edit1` / `cnt_insert1` | 0.58 / 0.39 | 0.98 / 0.83 | 1.00 / 0.83 |
| counting: `cnt_edit2` | 0.24 | 0.18 | 0.19 |

**HERBench, natural video (cell D1, 2026-12-12): the oracle read is flat in N where the plain read falls.**
The three tasks whose plain read falls with N, every row, evidence frames always in view, 512 px frames.

| task (rows) | reading | N = 8 | 16 | 32 | 64 | 128 | O - P at N = 128 |
|---|---|---|---|---|---|---|---|
| `TSO` shot ordering, 4 evidence moments (152) | P | 0.559 | 0.441 | 0.342 | 0.296 | 0.309 | |
| | O | 0.697 | 0.697 | 0.691 | 0.697 | 0.691 | +0.382 [+0.289, +0.467] |
| `AC` action count, one evidence moment on 115 rows (144) | P | 0.688 | 0.631 | 0.597 | 0.424 | 0.292 | |
| | O | 0.906 | 0.844 | 0.819 | 0.826 | 0.819 | +0.528 [+0.444, +0.611] |
| `FAM`, 4 evidence moments (158) | P | 0.722 | 0.639 | 0.633 | 0.595 | 0.601 | |
| | O | 0.722 | 0.722 | 0.722 | 0.722 | 0.722 | +0.120 [+0.044, +0.196] |

- This is oracle evidence for the mechanism on natural video: hiding the other frames removes the fall with N.
  It rests on `TSO` (and, smaller, `FAM`). **`AC` does not count as evidence:** its answer is the number of
  occurrences, the oracle shows exactly that many frames, and the reader answers the number of frames it is shown
  (116 of 128 rows at N = 8; with one frame kept it answers "1" on 93 % of rows whether or not the frame is the
  evidence). The same holds for any counting task read behind an oracle (VNBench `cnt_*`, MMReD counts).
- The gate there is a partial result. A probe fitted on HERBench only (5 folds by video, one fold seed) gives on
  `TSO` 0.559 / 0.572 / 0.586 / 0.507 / 0.487: G - P +0.211 [+0.118, +0.303] at N = 64 and +0.178 [+0.105, +0.257]
  at N = 128, about half of the oracle gain. On `AC` and `FAM` it is below the plain read at N = 8 (-0.234, -0.127)
  and reaches +0.181 on `AC` only at N = 128. The probe misses 0.7 of the 4 `TSO` evidence frames at every N and
  its false frames grow with N (0.4 -> 14.3 per question).
- The other eight HERBench tasks are flat in N on the stored 50-row ladder: answerable from the question text
  (`AG*`) or not read correctly from the evidence frames either (`MEGL`, `MPDR`, `SVA`).

**VNBench notes.**

- G is flat in N (0.88, 0.87, 0.87, 0.87, 0.88 at N = 8..128) and within 0.011 of the oracle.
- `cnt_edit2` fails on the needle frames alone: a perception limit, not a length effect.
- Official uniform sampling (needles are found only if sampled): G 0.51 / 0.74 / 0.82 / 0.84 against P 0.49 / 0.67 /
  0.68 / 0.65 at N = 16 / 64 / 128 / 256.
- Position control (cell C2): kept frames placed at far positions still give 0.868 at VNBench N = 64 (O 0.879,
  P 0.717). The gain comes from removing the other frames, not from moving the evidence closer to the question.

Tables: `outputs/mechanism/c1/DECOMPOSITION.md`, `outputs/mechanism/c2/POSITIONS_vnbench_N64.md`,
`outputs/scaleup/vnbench/qwen2.5-vl-7b/s4_method/TWOPASS_BY_TASK_K.md`, `.../TWOPASS_UNIFORM.md`,
`outputs/mechanism/d1_herbench/D1_TABLES.md`, `outputs/mechanism/dataset_screen/GAP_herbench_minerva.md`.

## 4. Alternatives to the gate

| alternative | result |
|---|---|
| a larger frozen model (32B, cell B3) | falls with N too (section 1) |
| frame selection by SigLIP similarity (cell B2) | VNBench N = 64: 0.69 to 0.73 against G 0.868; MMReD N = 64: 0.30 to 0.32 against G 0.446 |
| fine-tuning the reader (plain LoRA, train N <= 16, 8 epochs, 3 seeds, cell B1) | MMReD 24 types: 0.874 / 0.784 / 0.638 / 0.542 / 0.481 at N = 8..128 against P 0.515 / 0.415 / 0.348 / 0.285 / 0.220 and G 0.562 / 0.547 / 0.481 / 0.447 / 0.372 (3-epoch adapters: 0.798 / 0.725 / 0.606 / 0.518 / 0.426) |
| the same, on the 7 types with one evidence frame | LoRA 0.932 / 0.887 / 0.790 / 0.703 / 0.635; G 0.663 / 0.734 / 0.663 / 0.706 / 0.626; oracle read 0.826 / 0.834 / 0.820 / 0.843 / 0.820 |
| fine-tuned reader behind the gate (cell E1, 3-epoch adapters, 19 gateable types) | 0.768 / 0.791 / 0.732 / 0.704 / 0.642, against the same adapters on every frame 0.836 / 0.760 / 0.634 / 0.555 / 0.467 |
| 32B behind the gate (cell E1, 19 gateable types) | +0.03 to +0.10 over the 7B with the same readout |

- **B1 landed in its "changes the claim" column (2026-12-14).** The pre-stated expectation was that the LoRA lift
  collapses at N >= 32. It does not: LoRA - P is +0.36 at N = 8 and +0.26 at N = 128, and the fine-tuned reader is
  above the frozen gate at every length over all types. The adapters pass the not-undertrained rule (best
  validation epoch 6, 5, 4 of 8).
- What holds: fine-tuning raises the level and keeps the slope. On the one-evidence-frame types LoRA falls 0.30
  from N = 8 to 128, the frozen model's own fall, while the oracle read is flat; from N = 64 the frozen gate
  equals the trained reader. The gate helps the fine-tuned reader from N = 16 on (E1).
- Answers above 16, never seen in training: 1 right of 318 over the three seeds.
- Not run: the 8-epoch adapters behind the gate.

Tables: `outputs/mechanism/b2/SELECTION_mmred.md`, `outputs/mechanism/b1_lora/LADDER_8ep_vs_frozen.md`,
`outputs/mechanism/b1_lora/LADDER_3ep_vs_frozen.md`, `outputs/mechanism/e1_readers/E1_E2_TABLES.md`.

## 5. What the gate does not fix: the count

Accuracy against the count the question asks for, pooled over N = 8..128 (per-N cells are in the table file; on
VNBench the gated cells are the same at every N). The two MMReD columns are the best reader of each type.

| count | VNBench `cnt_edit1`, G | VNBench `cnt_insert1`, G | VNBench `cnt_insert1`, P at N = 128 | MMReD `crowd_count`, LoRA on oracle sets | MMReD `steps_in_room`, 32B on oracle sets |
|---|---|---|---|---|---|
| 1 | 1.00 | 0.85 | 0.96 | 0.95 | 0.94 |
| 2 | 1.00 | 0.94 | 0.72 | 0.74 | 0.89 |
| 3 | 0.98 | 0.94 | 0.39 | 0.16 | 0.50 |
| 4 | 0.98 | 0.87 | 0.04 | 0.31 | 0.88 |
| 5 | 0.95 | 0.62 | 0.00 | 5-8: 0.31 | 5-8: 0.30 |
| 6 | 0.92 | 0.65 | 0.00 | 9-16: 0.14 | 9-16: 0.23 |
| 17+ | | | | 0.00 | 0.02 |

- VNBench: without the gate, counting fails from 3 to 4 needles and gets worse with N. Behind the gate it holds to
  4 needles on both tasks and to 6 on one.
- MMReD, only the evidence frames shown (oracle sets), so the task is "count the frames you see":
  - the frozen 7B is right at count 1 on `steps_in_room` (18 of 18) and almost never above it; on `crowd_count` it
    is right on 1 row of 250;
  - the frozen 32B counts on `steps_in_room` at short N (count 5-8 at N = 8: 6 of 7; count 9-16 at N = 16: 5 of 6)
    and loses it from N = 32 (count 9-16: 7 of 19, then 1 of 16, 0 of 16); on `crowd_count` it is right at 0 and 1
    and on no row at 2 or more;
  - the fine-tuned reader falls from 0.95 at count 1 to 0.16-0.31 at 3-4 on `crowd_count`; on `steps_in_room` it
    answers the step number printed on the last kept frame on a quarter to a half of the rows.
- No reader is right on counts above 16 (2 rows of 530 over the oracle-set cells). At N = 128 the answer is above
  16 on 96 % of `crowd_count` rows and 60 % of `steps_in_room` rows, so most of the fall of these types with N
  comes with the answers getting larger.
- On `rooms_visited` the fine-tuned reader answers "4" on 87 % of videos from N = 16 on, whatever the answer is.
- The gate does nothing on five MMReD types where every frame is evidence.
- Analysis (cell E2, not part of the method): on the eight "first / last time" types, keeping one frame of the
  oracle set lifts the frozen 7B from 0.78 -> 0.47 to 0.98 at every N. The error behind a perfect gate was the
  read choosing among several kept frames.

Tables: `outputs/mechanism/count_axis/COUNT_AXIS.md`, `outputs/mechanism/e1_readers/E1_E2_TABLES.md`.

## 6. Limits that a reader of the paper should know

- The causal test (section 3) is on one backbone. The mechanism measurements are on two.
- VNBench needles are inserted into the video, and the probe there largely detects inserted content. On natural
  video (HERBench, section 3) the fall with N is removed by the oracle read, and the fitted probe recovers about
  half of that on one task. On MINERVA the oracle read gains +0.04 at N = 64: no fall with N to remove.
- The probe is trained with frame-level evidence labels.
- MMReD rows are 50 per type per N; a per-type number moves by about 0.07 by chance.
- Counts above 16 never appear in training data (train N <= 16), so long-N count cells mix two failures.

## 7. Where everything is

- One row per cell: `outputs/mechanism/INDEX.md`. Full log with job ids: `outputs/mechanism/STATE.md`.
- Earlier stored ladders used above: `outputs/scaleup/{mmred,vnbench}/qwen2.5-vl-7b/s4_method/`.
- The log before 2026-10: `docs/archive/RESULTS_2026-06_to_2026-09.md` (proposed location).
