# Gate sprint results (2026-10-14 21:35 → 2026-10-15, autonomous; brief `outputs/scaleup/GATE_SPRINT_24H_2026-10-14.md`)

Status legend: DONE = number in STATE.md with its run dir; RUNNING / QUEUED = not yet landed (this file is updated as they do).
Every number below traces to `outputs/scaleup/STATE.md` entries dated 2026-10-14 21:35 onward and the files they name.

## 1. The headline of the night: the VNBench gate is mostly a splice detector (A2, A1)

| control | VNBench planted N16, 2-fold by haystack | pre-registered |
|---|---|---|
| question-first fenced probe (the deployed gate) | L20 acc 0.990 / AUC 0.999 | — |
| **question-BLIND fenced probe** (frames before the question, each block sees only its frame) | **L12 0.953 / 0.997, L20 0.946 / 0.996** | AUC < 0.65 |
| blind, leave-one-task-out | L20 acc 0.982 / AUC 0.989 (question-first LOTO: 0.934) | — |
| layer sweep, question-first, every layer 1..28 | AUC 0.99 at layer 1, 0.999 from 13; acc 0.926 → 0.991 (L17) → 0.992 (L28), no decline | drop by L28 |

On MMReD and HERBench the same blind control is at chance (0.49; 0.53-0.57). On VNBench the needles are spliced
frames the model's state separates without the question, from the first decoder layer. Consequences: the VNBench
per-frame gate accuracy, its transfer across the nine VNBench tasks and its layer curve describe artifact detection;
the question adds the last 2-4 points. The two-pass "flat in N" result still stands as a READ result behind a
near-oracle gate. The relevance claims (question-conditioned selection) rest on MMReD, HERBench and MINERVA.
Pipeline test (F8): the blind L20 gate deployed in the two-pass read on fold A at N=64 reads **0.847 vs 0.878** for
the question-first gate. It misses nothing (0.02 missed per question) but its specificity, 0.95 at N=16, becomes 3.96
false frames per question at N=64 (exact set 0.685 vs 0.911), and the read pays on counting and picture ordering
(cnt_edit1 0.90 vs 0.99, cnt_insert1 0.80 vs 0.89, ord_insert2 0.89 vs 0.97). The needle is found without the
question; the question is what rejects the haystack precisely enough to read behind, and that gap grows with N.

## 2. Calibration (D1): one gate for every dataset whose labels it has seen

| fit | VNBench recall / spec | HERBench | MMReD |
|---|---|---|---|
| in-domain 5-fold (three separate probes) | 0.994 / 0.993 | 0.530 / 0.862 | 0.972 / 0.978 |
| **union 5-fold, one probe, one threshold, 45 question types** | 0.983 / 0.988 | 0.540 / 0.849 | 0.962 / 0.969 |
| leave-one-dataset-out (train on the other two) | 0.580 / 0.668 | 0.917 / 0.214 | 0.550 / 0.286 |

Pooling labels reproduces every dataset's own operating point within 1-2 points; an unseen dataset still breaks the
cut while the ranking survives. Calibration is a label-coverage problem. Files: `s2_gate/fits/union_5fold.json`,
`UNION_L20.md`, `LODO_L20.md`; deployable gates `gate_L20_union.npz`, `gate_L12_union.npz` (F3 uses them).

## 2b. The relevance layer sweep (F9, MMReD): layer 20 is the measured optimum

Official MMReD seq_len_8 train (24 types, blind control at chance), every decoder layer, 5-fold by qid: acc / AUC
0.738 / 0.826 (L1) → 0.829 / 0.925 (L8) → 0.869 / 0.951 (L12) → 0.918 / 0.978 (L16) → 0.948 / 0.990 (L18) →
**0.968 / 0.9961 (L20)** → 0.958 / 0.994 (L24) → 0.956 / 0.9925 (L28). The "where was A when B first appeared" family
peaks at L20 too (0.94-0.985) and loses 0.02-0.04 by L24-28. Relevance is assembled through the middle of the stack and
written into the slot by layers 19-20; the last eight layers lose a little of it, while the VNBench splice signal stays
flat to L28. The deployed layer is the optimum, and an early exit at L20 saves 29 percent of the scan. The seq_len_16
split replicates the curve layer for layer (L1 0.792 / 0.867, L12 0.889 / 0.959, L18 0.952 / 0.992, **L20 0.974 /
0.9970**, L24 0.967 / 0.996, L28 0.962 / 0.9946; `layers28_seq16_train_5fold.json`).

HERBench isolated N=16 at 1 MP (F9b, 1,018 rows, 28 layers, 5-fold by video; `herbench/.../s2_fit/layers28_isolated_N16_
mp1003520_5fold.json`): L1 0.685 / 0.555, L12 0.717 / 0.659, L20 0.782 / 0.765, L21 0.792 / 0.779, then flat to L28
(0.794 / 0.780). No peak and no decline: the three datasets have three layer curves (VNBench saturates at layer 1, MMReD
rises and falls around L20, HERBench rises to L21 and holds). Resolution changes nothing (native full-res L20 0.806 /
0.774; TSO 0.93 / SVA 0.90 there, 0.92 / 0.89 at 1 MP). Per task at the best layer: TSO 0.93, SVA 0.88, AC 0.76, FOM 0.76,
ASII 0.74, FAM 0.73, AGBI 0.70, AGLT 0.63, MPDR 0.57, AGAR 0.55, MEGL 0.55. The action tasks never clear 0.85, so no
HERBench-trained gate cell followed (it would re-create the TSO / SVA operating point the union gate already has). A
pointwise still of an action is ambiguous; the next real-footage test is the gate on multi-frame units.

## 3. The head is not the limit (D2)

In domain (2-fold by haystack, N16 → N16+64): MLP L20 0.991 vs logistic 0.989; concat 12+20+24 logistic 0.983, MLP
0.992. Leave-one-task-out: logistic L12 0.972 / L20 0.934 / L24 0.944; MLP 0.978 / 0.958 / 0.966; concat logistic
0.953. Nothing beats the L12 logistic across tasks. (Read with section 1: on VNBench "across tasks" means across
needle kinds of the same splice.)

## 4. Where the gate's cost sits (D3, `s4_method/LEAK_CURVE.md`)

False frames per question 0.05 / 0.13 / 0.31 / 0.64 / 0.99 at N = 8..128 (linear), missed 0.01 flat, exact set
0.961 → 0.903; exact-set rows read at 0.886-0.897 at every N; rows with one leak 0.75-0.94, three or more 0.63, a
missed needle 0.41-0.47. The leaks are on the inserted-picture tasks (cnt_edit2 1.10, ord_insert2 1.00, ret_insert2
0.72, cnt_insert1 0.51 per question) and almost absent on the edits (<= 0.21). Uniform grid: true frames per question
1.8 → 28.7, exact set 0.934 → 0.515, so the 1 s merge is what holds 0.836 at N=256.

## 5. Threshold-free and label-free reads (C1, C1b, C1c, C1d, F10, F13): closed

Same 673 fold-A rows, planted N=64, gate fit B; thresholded two-pass = 0.878.

| read | pooled | counting (edit1 / insert1 / edit2) | ordering | retrieval | mechanism |
|---|---|---|---|---|---|
| thresholded (the method) | 0.878 | 0.99 / 0.89 / 0.19 | 1.00 / 0.99 / 0.97 | 1.00 / 0.97 / 0.91 | 3.6 frames read, 0.75 false |
| rank-and-extend, gate ranking, start 4, patience 2 | 0.844 | 0.77 / 0.76 / 0.24 | 1.00 / 0.97 / 0.92 | 1.00 / 1.00 / 0.93 | 579 / 673 rows stop at 6 blocks; every wrong cnt_edit1 row saw the gold count earlier and lost it (count = k + leaks / B) |
| rank-and-extend, model's own yes/no ranking (label-free) | 0.814 | 0.80 / 0.77 / 0.23 | 0.93 / 0.91 / 0.75 | 1.00 / 1.00 / 0.95 | plus missed needles 0.16 / question, 26 / 75 ord_insert2 rows miss one in the top 6 |
| rank-and-extend, gate ranking, start 1, patience 2 (C1c) | 0.799 | 0.86 / 0.77 / 0.23 | 0.85 / 0.85 / 0.84 | 1.00 / 1.00 / 0.96 | under-reads: 371 / 673 rows stop at three blocks, every wrong ordering row is missing a needle; 1.4 false frames |
| rank-and-extend, gate ranking, start 1, patience 3 (C1d) | 0.838 | 0.78 / 0.71 / 0.22 | 1.00 / 0.96 / 0.89 | 1.00 / 1.00 / 0.95 | ordering back, counting over-read again: 3.5 false frames, 5.5 reads per row, sets of 4-16 blocks |

In-scan judge ranking quality (F10, 2-fold): AUC 0.960 vs the probe's 0.999; recall at spec 0.95 0.78 vs 1.00;
ord_insert2 0.93 / 0.54, ret_insert2 0.956 / 0.79, edits 0.97-1.00. The honest claim stays "label-free ranking (at a
measured cost of 0.04 AUC), supervised threshold (worth ~3.4 points over answer stability)". The {start, patience}
family brackets the thresholded read from both sides (too few blocks loses ordering, too many loses counting) and tops
out 3.4-4 points below it; a wrong answer is as stable as a right one, so answer stability is not an estimator of k.
Cost: 3-5.5 reads per row made these runs 50-65 min against 20 min for the thresholded two-pass on the same rows.

Reader-derived labels (F13, the brief's open week-1 row; `s2_gate/fits/DERIVED_LABELS_L20_L12.md`): inside each question
the top-k blocks by the model's in-scan yes/no log-odds, k = the answer's cardinality (ret 1, ord 4, cnt = the gold
number; that count equals the true evidence count on 8 of 9 tasks and never on cnt_edit2, which counts objects inside
one picture). Derived set = true set on 0.78 of questions (0.87 without cnt_edit2; ord_insert2 0.62). A probe fitted on
those labels and tested against construction labels, 2-fold by haystack, L20: pooled 0.926 / AUC 0.980 (0.964 / 0.987
without cnt_edit2) vs 0.991 / 0.999 on construction labels; L12 0.916 / 0.972 vs 0.971 / 0.999. The band (>= 0.98 /
0.995) is not met: the model's own verdicts reproduce the ranking and lose 2.7-6.5 points of per-frame threshold
accuracy, concentrated on the ordering tasks where the judge ranks worst. Splice caveat (VNBench).

## 6. The unit (D4, F5, F6)

Label-free change points on the LM block states: VNBench planted N=64, L20, z=1: boundary recall 0.983, evidence
purity 0.979, M/N 0.31 (a needle gets its own segment; replaces the 1 s merge on splices). HERBench uniform N=64:
boundary recall 0.11-0.24, purity <= 0.17; dense N=256 trailers: 0.32 / 0.44-0.52 (slot), 0.13 / 0.23-0.34 (pool).
The LM states do not expose the shot structure the human intervals follow; with section 1, the VNBench success is
the splice contrast. Vision-side units (F6, SigLIP-B embeddings, question-blind, same rule and labels): VNBench
planted N=64 boundary recall 0.922 / purity 0.915 (nearly the L20 slot's 0.983 / 0.979: the splice is visible); HERBench
dense N=256 trailers 0.43 / 0.48-0.53 (slot 0.32 / 0.44-0.52); HERBench N=64 shot and action tasks purity 0.08-0.13
(TSO 0.13, SVA 0.10, AC 0.08, FAM 0.13, FOM 0.11; the pooled 0.83 is an artefact of the long-interval AG* / MEGL / MPDR
labels). Verdict: content-defined events isolate spliced needles with any feature and recover human evidence intervals
with none, on any grid tried (frame spacing 2.4 s on trailers to 13-15 s on egocentric footage at N=64). The 1 s merge
stays the unit rule; segmentation is not a lever on real footage.

## 7. The relational row (A3): unmeasurable on MINERVA with its labels

Pointwise probe, planted N=16, 1,141 rows, 5-fold by video: L20 AUC 0.64 pooled, 0.57-0.70 per type (cause 0.58,
temporal 0.59, goal 0.57 lowest; situational 0.70, counterfactual 0.68, reading / object 0.67 highest); LOTO 0.65;
VNBench→MINERVA 0.63. Labels are regex-parsed points ("lower bound"); the evidence-only read lifts the question-only
baseline only from 0.19 to 0.42. The blind control reads at AUC 0.52-0.53 (chance), so the 0.64 is question-conditioned
and small: MINERVA, MMReD (0.49) and HERBench (0.53-0.57) are the three natural-evidence datasets whose blind control is
at chance; VNBench is the one spliced dataset where it is not.

## 7b. One gate, three benchmarks (F3a-g)

First two-pass read on HERBench, oracle gate, planted N=64 at 1 MP, 532 rows: 0.630 [0.588, 0.669] = the evidence-only
read of the UNIT table (0.633) per task to the second decimal (TSO 0.74, AC 0.70, FAM 0.76, FOM 0.72, ASII 0.84, AGBI 0.96,
SVA 0.30, MEGL 0.18). The packed read behind an oracle gate is the evidence-only read at any N on real footage too.

MINERVA planted N=64 at 1 MP, 489 rows: plain read 0.321 (F3g); two-pass behind the oracle gate **0.364** (F3c; = the
evidence-only read 0.362); two-pass behind the union gate, which has no MINERVA labels, **0.274** (F3d): the gate keeps
6.7 blocks with 6.2 false and 2.4 missed of 3.0 evidence frames. So on MINERVA the whole room a gate has is 4 points
(the labels are a lower bound and the frames are hard), and a gate whose labels do not cover the dataset spends it
twice over, the pipeline form of the leave-one-dataset-out row.

VNBench planted N=64, all 1,344 rows, two-pass behind the union gate (F3e): 0.876 [0.859, 0.894] vs 0.866 for the two
fold gates, 0.17 false and 0.00 missed per question. Caveat: the union gate saw every VNBench N=16 haystack and the N=64
rows reuse those haystacks (the footage leak the fold split prevents), so the fair reading is "one gate trained on three
datasets costs VNBench nothing", not "+1 point". The three-benchmark gate row so far: VNBench 0.876 (no loss),
MINERVA 0.274 vs plain 0.321 (no labels: harmful), HERBench below.

HERBench planted N=64 at 1 MP, 532 rows: plain dense read (F3f) **0.558 [0.517, 0.600]**, two-pass behind the union gate
(F3b) **0.513 [0.470, 0.555]**, two-pass behind the oracle (F3a) **0.630**. The gate kept 5.9 blocks, 4.8 false, 1.8 missed
of 2.85 evidence frames; exact set 0.024. The failure is per-task calibration in both directions (table
`herbench/.../s4_method/HERBENCH_ROWS_N64.md`):

| task | plain | union gate | oracle | text-only | gate recall / spec | rows with nothing kept |
|---|---|---|---|---|---|---|
| TSO | 0.38 | **0.62** | 0.74 | 0.14 | 0.92 / 0.92 | 0.00 |
| SVA | 0.30 | 0.32 | 0.30 | 0.30 | 0.89 / 0.89 | 0.00 |
| FAM | 0.64 | 0.50 | 0.76 | 0.44 | 0.13 / 0.97 | 0.46 |
| FOM | 0.70 | 0.48 | 0.72 | 0.30 | 0.20 / 0.88 | 0.24 |
| AC | 0.30 | 0.06 | 0.70 | 0.04 | 0.01 / 0.999 | 0.96 |
| ASII | 0.76 | 0.76 | 0.84 | 0.68 | 0.30 / 0.91 | 0.20 |
| AGAR | 0.94 | 0.75 | 0.72 | 0.72 | 0.41 / 0.76 (15.8 kept) | 0.16 |
| AGBI / AGLT | 0.94 / 0.84 | 0.90 / 0.82 | 0.96 / 0.82 | 0.84 / 0.82 | 0.50 / 0.88; 0.32 / 0.93 | 0.20 / 0.32 |
| MEGL / MPDR | 0.20 / 0.28 | 0.20 / 0.32 | 0.18 / 0.22 | 0.16 / 0.28 | 0.02 / 0.98; 0.10 / 0.96 | 0.64 / 0.44 |

Only TSO and SVA, the two tasks the transfer fits ranked at AUC 0.87, have a usable operating point; on the action,
counting and egocentric tasks the probe's recall at the union threshold is 0.01-0.20 and the read behind it is the
question-only read (AC 0.06 = T 0.04). Where the gate does have an operating point it pays: TSO goes from plain 0.38 to
0.62 (oracle 0.74). The loss is recall, not leaks: rows whose kept set covers every evidence frame read plain 0.619 /
union 0.683 / oracle 0.698 despite 10 false frames per question; rows with a missed frame 0.539 / 0.461 / 0.608. Net:
+6 over plain where the gate recalls the evidence, -8 where it does not, -4.5 pooled; the oracle is +7 over plain. The
three-benchmark gate row is complete: VNBench 0.876 (no loss; splice), MMReD per-frame 0.962 / 0.969, HERBench 0.513 vs
plain 0.558 vs oracle 0.630 (harmful), MINERVA 0.274 vs plain 0.321 vs oracle 0.364 (harmful). The D1 table predicted
it (HERBench 0.54 / 0.85 at N=16); the fix is a better per-frame signal on real footage, not a threshold (F9b, the 1 MP
layer sweep, is the first test). Cost note: at 1 MP the dense plain read is 76k tokens per row (31 s) against the
two-pass's 64 block forwards of 1.2k plus a 7k read (27 s); the scan is the cost, and a gate buys accuracy, not time.

## 8. Size (B1, F11): the 3B's state is as good a splice gate as the 7B's, and a much worse relevance gate

Qwen2.5-VL-3B, same layout, frames and labels, all 36 layers, 2-fold by haystack: a real peak at layers 22-28 (acc
0.985-0.987, AUC 0.9987, best L27 0.9869) and a decline after L31 (L36 0.971) that the 7B does not show; 0.3-0.5 points
of per-frame accuracy behind the 7B (0.990-0.992). Leave-one-task-out: 0.973-0.979 / AUC up to 0.993 at almost every
layer, i.e. the 7B's best transfer layer (L12 0.972) and above its deployed one (L20 0.934). On VNBench this is splice
detection (section 1).

The relevance test (F11): the same 3B on official MMReD seq_len_8 train, the same 1,200 rows / 9,600 frames / layout as
the 7B's sweep in section 2b, 36 layers, 5-fold by group:

| | 7B (28 layers) | 3B (36 layers) |
|---|---|---|
| peak layer, acc / AUC / recall at spec 0.95 | L20: 0.968 / 0.996 / 0.981 | L27: 0.869 / 0.947 / 0.726 |
| curve | L1 0.738 / 0.826, L12 0.869 / 0.951, L20 peak, L28 0.956 / 0.993 | L1 0.743 / 0.828, L12 0.795 / 0.891, L20 0.816 / 0.916, L27 peak, L36 0.840 / 0.929 |
| index-named types (room / char / n_char / char_on_char at_frame, first_app, n_empty) | 0.999-1.000 | 0.982-1.000 |
| first_at_room, last_at_room, final_app, crowd_count, crowded_room, who_spend | 0.977-0.999 | 0.856-0.909 |
| compositional types (room_on_char / n_room_on_char / char_on_char first or final app, steps_in_room) | 0.940-0.999 | 0.736-0.795 |

Both models peak at about three quarters of their depth and decline afterwards. The per-frame signal the gate reads is
three things that scale differently: a splice or a frame named in the question is in a 3B's state as in a 7B's;
relevance that composes two entities inside the block ("the frame where A was when B first appeared") is in the 7B's
layer-20 state at AUC 0.98 and in the 3B's best layer at 0.75-0.80. Q2's answer is therefore split: a small proxy
gates needles, the relevance gate needs the 7B. The head does not close it (F12, same capture and folds): MLP L27 0.884 /
0.962, MLP L20 0.876 / 0.958, concat 20+27+32 logistic 0.865 / 0.949 and MLP 0.881 / 0.962, i.e. 1.5 of the 10 points
and 0.015 of the 0.049 AUC; the 7B's own MLP gain was 0.2 points (section 3).

## 8b. Reader swap (F7a): the 32B reads the 7B's kept frames

Same kept sets (folds A+B, planted N=64, 3.52 blocks per question, 0.64 false): 32B **0.903** vs 7B 0.866 (+3.7).
cnt_edit1 1.000 / 0.965, cnt_insert1 0.940 / 0.793, cnt_edit2 0.340 / 0.200, ord_insert2 0.940 / 0.967, retrieval
1.00 / 1.00 / 0.93. Predicted 0.91 / 0.95 / 0.34; measured 0.903 / 0.940 / 0.340. One second per row: the scan is not
repeated, so the 32B row costs 1.1x the 7B two-pass. Behind the oracle sets the 32B reads 0.910 (F7b): the fitted gate
costs it 0.7 points, as it costs the 7B 1.1.

Official grid, N=256 with the 1 s merge, all four option orders, the 32B reading the 7B's kept sets (F7d): **circular
0.841** (7B 0.821, published 7B-class 0.338): retrieval 0.967, ordering 0.949, counting 0.609 (7B 0.553); cnt_edit1
0.953, cnt_insert1 0.800, cnt_edit2 0.073 (try-0 0.333). Try-0 0.892: the option-order loss is 5 points and is now the
largest lever left. Eight tasks without cnt_edit2: 0.938 circular (7B 0.912). Official grid N=64 without the merge
(F7c, coverage 0.95): circular 0.695 (7B 0.677), try-0 0.779 (7B 0.737), vote 0.767; the reader swap adds +1.8 at N=64
and +2.0 at N=256 circular, +3 to +4 at try-0; the N=64 number is bounded by needles outside the grid's view.

Order sensitivity, measured: a majority vote over the four option orders (an analysis, outside the model) takes the
32B from circular 0.841 to 0.887 (try-0 0.892), the 7B at N=256 from 0.821 to 0.858, the 7B at N=64 from 0.677 to
0.730. The circular loss is almost entirely the reader's order sensitivity; an in-model permutation-averaged letter
readout on the kept frames is the readout cell that would claim it.

## 9. Follow-ups under the 24 h extension

Done: F3a / c / d / e / g (one gate, three benchmarks), F6 (SigLIP units), F7a-d (reader swap and order sensitivity),
F8 (blind gate in the two-pass), F9 MMReD seq8 and seq16 sweeps, F9b (HERBench 28-layer sweep at 1 MP), F10 (in-scan
judge ranking), F11 / F12 (the 3B's MMReD relevance sweep and head test), F13 (reader-derived labels), C1c / C1d, F3b /
F3f (the HERBench union-gate and plain rows). Nothing running at 08:10 on 2026-10-15. Cost: 33 GPU jobs / 36 GPU-h (8
lost to two 4 h timeouts), 24 CPU jobs.
