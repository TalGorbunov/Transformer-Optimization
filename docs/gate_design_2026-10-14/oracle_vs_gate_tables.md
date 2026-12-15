# Evidence-only read vs the trained gate, per task, per dataset, per backbone (compiled 2026-10-16)

Every number is recomputed from the run's `eval.csv` (folds pooled, newest run per cell) or read from the fit CSVs
named in the provenance list at the end. "Two-pass oracle" = fenced scan, the labelled evidence blocks kept, the kept
frames re-read unfenced in the official layout; it equals the unfenced evidence-only read (regime E of the UNIT table)
on every dataset. "Fold gates" = the L20 logistic probe trained on the other VNBench haystack fold; "union gate" = one
L20 probe and one threshold trained on VNBench + HERBench + MMReD labels (no MINERVA labels).

## 1. Gate accuracy per dataset, per frame (before deployment)

| dataset (fit rows) | backbone | layer | per-frame acc | AUC | recall / spec | question-blind AUC | protocol |
|---|---|---|---|---|---|---|---|
| VNBench planted N16 | Qwen2.5-VL-7B | 20 | 0.995 | 0.999 | 0.997 / 0.995 | 0.996 (splice) | held-out haystack fold |
| VNBench planted N16 | Qwen2.5-VL-3B | 27 | 0.987 | 0.999 | 0.989 / 0.986 | not run | 2-fold by haystack |
| VNBench planted N16 | union gate (7B) | 20 | 0.986 | 0.998 | 0.983 / 0.988 | | 5-fold, 45 types |
| MMReD seq8 train | Qwen2.5-VL-7B | 20 | 0.968 | 0.996 | 0.970 / 0.966 | 0.49 | 5-fold by question |
| MMReD seq8 train | Qwen2.5-VL-3B | 27 | 0.869 | 0.947 | 0.868 / 0.871 | | same rows and folds |
| MMReD N8+N16 (D4 protocol) | Qwen2.5-VL-7B | 20 | 0.975 | 0.998 | 0.975 / 0.974 | 0.49 | held out by question |
| MMReD N8+N16 (D4 protocol) | InternVL3.5-8B | 21 | 0.928 | 0.982 | 0.922 / 0.933 | 0.49-0.50 | same |
| MMReD N8+N16 (D4 protocol) | Gemma-3-12B | 27 | 0.921 | 0.980 | 0.918 / 0.923 | 0.49-0.51 | same |
| MMReD N8+N16 | union gate (7B) | 20 | | | 0.962 / 0.969 | | 5-fold |
| HERBench isolated N16, 1 MP | Qwen2.5-VL-7B | 20 | 0.782 | 0.765 | 0.516 / 0.841 | 0.53-0.57 | 5-fold by video |
| HERBench isolated N16, 1 MP | Qwen2.5-VL-7B | 21-28 | 0.79 | 0.78 | 0.54 / 0.85 | | plateau, no peak |
| HERBench N16 | union gate (7B) | 20 | | | 0.540 / 0.849 | | 5-fold |
| MINERVA planted N16 | Qwen2.5-VL-7B | 20 | 0.710 | 0.640 | 0.407 / 0.775 | 0.53 | 5-fold |
| MINERVA | union gate (7B) | 20 | no MINERVA labels in the fit | | | | |

Per-frame accuracy on HERBench and MINERVA is inflated by the class balance (positives 0.19 / 0.18): a gate that drops
everything scores 0.81 / 0.82. Recall and specificity are the honest columns there.

### Deployed at N=64, per question

| dataset | gate | evidence/q | kept/q | false/q | missed/q | exact set | frame recall | frame spec | rows kept 0 |
|---|---|---|---|---|---|---|---|---|---|
| VNBench | fold gates | 2.90 | 3.52 | 0.64 | 0.01 | 0.908 | 0.995 | 0.990 | 0.00 |
| VNBench | union | 2.90 | 3.06 | 0.17 | 0.00 | 0.920 | 0.999 | 0.997 | 0.00 |
| HERBench (1 MP) | union | 2.85 | 5.91 | 4.83 | 1.77 | 0.024 | 0.379 | 0.921 | 0.33 |
| MINERVA (1 MP) | union | 2.95 | 6.74 | 6.16 | 2.37 | 0.014 | 0.195 | 0.899 | 0.36 |

## 2. VNBench, Qwen2.5-VL-7B, planted N=64 (150 rows per task; cnt_edit1 144)

| task | plain dense | two-pass oracle | two-pass fold gates | two-pass union gate | fold-gate AUC | deployed fold recall / spec |
|---|---|---|---|---|---|---|
| ret_edit1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 / 0.999 |
| ret_insert1 | 0.993 | 0.987 | 0.987 | 0.987 | 1.000 | 1.000 / 0.999 |
| ret_insert2 | 0.887 | 0.947 | 0.907 | 0.940 | 0.981 | 0.960 / 0.985 |
| ord_edit1 | 0.893 | 0.987 | 0.993 | 0.987 | 1.000 | 1.000 / 0.993 |
| ord_insert1 | 0.800 | 0.987 | 0.987 | 0.987 | 1.000 | 1.000 / 1.000 |
| ord_insert2 | 0.613 | 0.993 | 0.967 | 0.993 | 1.000 | 0.992 / 0.972 |
| cnt_edit1 | 0.632 | 0.986 | 0.965 | 0.993 | 1.000 | 1.000 / 0.997 |
| cnt_insert1 | 0.387 | 0.807 | 0.793 | 0.793 | 1.000 | 0.996 / 0.990 |
| cnt_edit2 | 0.247 | 0.207 | 0.200 | 0.213 | 1.000 | 0.988 / 0.971 |
| **ALL** | 0.717 | 0.877 | 0.866 | 0.876 | 0.999 | 0.995 / 0.990 |

Pooled across N (two-pass):

| N | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| plain dense | 0.84 | 0.79 | 0.76 | 0.72 | 0.69 |
| two-pass oracle | 0.885 | 0.877 | 0.878 | 0.877 | 0.891 |
| two-pass fold gates | 0.881 | 0.873 | 0.871 | 0.866 | 0.880 |

The earlier one-forward read, where the gate hides blocks inside the fenced forward, sits at 0.491 (oracle) / 0.481
(fold gates) at N=64: the read geometry, not the gate, was the loss there.

### 32B reader over the 7B's scan, planted N=64

| task | 32B reads oracle sets | 32B reads 7B fold-gate sets | 7B reads the same fold-gate sets |
|---|---|---|---|
| ret_edit1 | 1.000 | 1.000 | 1.000 |
| ret_insert1 | 1.000 | 1.000 | 0.987 |
| ret_insert2 | 0.940 | 0.927 | 0.907 |
| ord_edit1 | 1.000 | 1.000 | 0.993 |
| ord_insert1 | 0.987 | 0.987 | 0.987 |
| ord_insert2 | 0.980 | 0.940 | 0.967 |
| cnt_edit1 | 1.000 | 1.000 | 0.965 |
| cnt_insert1 | 0.953 | 0.940 | 0.793 |
| cnt_edit2 | 0.333 | 0.340 | 0.200 |
| **ALL** | 0.910 | 0.903 | 0.866 |

Official circular protocol behind the 7B fold gates (trained gate only, no oracle run): 7B 0.677 at N=64 and 0.821 at
N=256 merged; 32B reader 0.695 and 0.841.

### Gemma-3-12B and InternVL3.5-8B on VNBench, planted N=64 (oracle only, one fenced forward, no trained gate)

| task | Gemma plain | Gemma fenced oracle | InternVL plain (letters) | InternVL fenced oracle (letters) | Qwen 7B fenced oracle (same regime) |
|---|---|---|---|---|---|
| ret_edit1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ret_insert1 | 0.99 | 1.00 | 0.94 | 0.95 | 0.99 |
| ret_insert2 | 0.77 | 0.92 | 0.63 | 0.67 | 0.93 |
| ord_edit1 | 0.47 | 0.21 | 0.94 | 0.32 | 0.29 |
| ord_insert1 | 0.45 | 0.15 | 0.95 | 0.18 | 0.20 |
| ord_insert2 | 0.38 | 0.19 | 0.77 | 0.25 | 0.28 |
| cnt_edit1 | 0.48 | 0.25 | 0.68 | 0.25 | 0.17 |
| cnt_insert1 | 0.39 | 0.26 | 0.45 | 0.23 | 0.23 |
| cnt_edit2 | 0.27 | 0.23 | 0.23 | 0.31 | 0.32 |
| **ALL** | 0.58 | 0.47 | 0.73 | 0.46 | 0.49 |

## 3. HERBench, Qwen2.5-VL-7B, planted N=64 at 1 MP (50 rows per task; AGAR 32)

| task | text only | plain dense | evidence-only forward (E frame) | two-pass oracle | two-pass union gate | per-frame AUC L20 | deployed union recall / spec |
|---|---|---|---|---|---|---|---|
| TSO | 0.140 | 0.380 | 0.740 | 0.740 | 0.620 | 0.925 | 0.915 / 0.916 |
| SVA | 0.300 | 0.300 | 0.300 | 0.300 | 0.320 | 0.886 | 0.890 / 0.891 |
| AC | 0.040 | 0.300 | 0.680 | 0.700 | 0.060 | 0.742 | 0.011 / 0.999 |
| FAM | 0.440 | 0.640 | 0.780 | 0.760 | 0.500 | 0.718 | 0.130 / 0.969 |
| FOM | 0.300 | 0.700 | 0.740 | 0.720 | 0.480 | 0.737 | 0.200 / 0.883 |
| ASII | 0.680 | 0.760 | 0.840 | 0.840 | 0.760 | 0.739 | 0.300 / 0.912 |
| AGAR | 0.719 | 0.938 | 0.719 | 0.719 | 0.750 | 0.606 | 0.406 / 0.756 |
| AGBI | 0.840 | 0.940 | 0.960 | 0.960 | 0.900 | 0.692 | 0.500 / 0.876 |
| AGLT | 0.820 | 0.840 | 0.820 | 0.820 | 0.820 | 0.610 | 0.320 / 0.927 |
| MEGL | 0.160 | 0.200 | 0.180 | 0.180 | 0.200 | 0.541 | 0.020 / 0.983 |
| MPDR | 0.280 | 0.280 | 0.240 | 0.220 | 0.320 | 0.563 | 0.105 / 0.961 |
| **ALL** | 0.419 | 0.558 | 0.633 | 0.630 | 0.513 | 0.765 | 0.379 / 0.921 |

### Other backbones on HERBench: evidence-only forward only (no gate, no fence)

| task | InternVL text only | InternVL E frame lo | InternVL E frame hi | Gemma text only | Gemma E frame lo | Gemma E frame hi |
|---|---|---|---|---|---|---|
| TSO | 0.320 | 0.700 | 0.780 | 0.040 | 0.320 | 0.280 |
| SVA | 0.140 | 0.300 | 0.320 | 0.060 | 0.280 | 0.300 |
| AC | 0.580 | 0.800 | 0.760 | 0.260 | 0.780 | 0.760 |
| FAM | 0.460 | 0.660 | 0.680 | 0.300 | 0.440 | 0.420 |
| FOM | 0.320 | 0.660 | 0.660 | 0.280 | 0.500 | 0.480 |
| ASII | 0.740 | 0.840 | 0.760 | 0.420 | 0.600 | 0.600 |
| AGAR | 0.781 | 0.781 | 0.875 | 0.625 | 0.656 | 0.688 |
| AGBI | 0.940 | 0.940 | 0.980 | 0.860 | 0.880 | 0.860 |
| AGLT | 0.900 | 0.880 | 0.860 | 0.480 | 0.540 | 0.640 |
| MEGL | 0.320 | 0.280 | 0.260 | 0.200 | 0.160 | 0.260 |
| MPDR | 0.240 | 0.280 | 0.220 | 0.260 | 0.180 | 0.240 |
| **ALL** | 0.513 | 0.643 | 0.643 | 0.335 | 0.479 | 0.496 |

## 4. MINERVA, Qwen2.5-VL-7B, planted N=64 at 1 MP

| skill | n | plain dense | two-pass oracle | two-pass union gate | per-frame AUC L20 | deployed union recall / spec |
|---|---|---|---|---|---|---|
| reading | 50 | 0.440 | 0.620 | 0.420 | 0.673 | 0.273 / 0.882 |
| object_recognition | 50 | 0.340 | 0.460 | 0.260 | 0.666 | 0.239 / 0.907 |
| counting | 50 | 0.200 | 0.320 | 0.220 | 0.622 | 0.203 / 0.913 |
| numerical_reasoning | 50 | 0.300 | 0.340 | 0.340 | 0.643 | 0.260 / 0.835 |
| event_occurrence | 50 | 0.280 | 0.300 | 0.260 | 0.639 | 0.245 / 0.915 |
| spatial_perception | 50 | 0.220 | 0.280 | 0.220 | 0.665 | 0.165 / 0.924 |
| temporal_reasoning | 50 | 0.360 | 0.280 | 0.260 | 0.588 | 0.139 / 0.895 |
| cause_and_effect | 49 | 0.367 | 0.347 | 0.306 | 0.584 | 0.141 / 0.937 |
| counterfactual | 31 | 0.129 | 0.194 | 0.129 | 0.681 | 0.163 / 0.855 |
| situational_awareness | 30 | 0.600 | 0.500 | 0.267 | 0.696 | 0.135 / 0.915 |
| state_changes | 15 | 0.400 | 0.400 | 0.400 | 0.660 | 0.104 / 0.864 |
| goal_reasoning | 14 | 0.286 | 0.286 | 0.143 | 0.571 | 0.061 / 0.947 |
| **ALL** | 489 | 0.321 | 0.364 | 0.274 | 0.640 | 0.195 / 0.899 |

## 5. MMReD (official test splits): evidence-only forward per type, three backbones; no gate was deployed here

Evidence-only accuracy (regime E, unfenced, one frame per evidence unit; 50 rows per type and split). Types whose
evidence is the whole video (room_empty, rooms_visited, spend_*, where_spend) read all frames in E.

| type | text only (7B) | 7B seq8 | 7B seq16 | InternVL seq8 | InternVL seq16 | Gemma seq8 | Gemma seq16 |
|---|---|---|---|---|---|---|---|
| char_at_frame | 0.00 | 1.00 | 1.00 | 0.98 | 0.94 | 1.00 | 0.96 |
| char_on_char_at_frame | 0.00 | 0.48 | 0.48 | 0.92 | 0.96 | 0.80 | 0.90 |
| char_on_char_final_app | 0.16 | 0.76 | 0.76 | 0.84 | 0.78 | 0.84 | 0.80 |
| char_on_char_first_app | 0.12 | 0.84 | 0.98 | 0.74 | 0.70 | 0.68 | 0.72 |
| crowd_count | 0.18 | 0.00 | 0.00 | 0.00 | 0.00 | 0.03 | 0.00 |
| crowded_room | 0.00 | 0.94 | 0.78 | 0.76 | 0.66 | 0.94 | 0.82 |
| final_app | 0.00 | 1.00 | 1.00 | 0.92 | 0.80 | 0.96 | 1.00 |
| first_app | 0.00 | 1.00 | 1.00 | 0.92 | 0.92 | 0.98 | 1.00 |
| first_at_room | 0.08 | 0.89 | 0.80 | 0.95 | 0.90 | 0.98 | 0.98 |
| last_at_room | 0.20 | 0.68 | 0.53 | 0.88 | 0.67 | 0.80 | 0.51 |
| n_char_at_frame | 0.30 | 0.74 | 0.80 | 0.92 | 0.92 | 0.76 | 0.72 |
| n_empty | 0.26 | 0.56 | 0.56 | 0.54 | 0.44 | 0.36 | 0.56 |
| n_room_on_char_final_app | 0.36 | 0.74 | 0.62 | 0.76 | 0.64 | 0.50 | 0.40 |
| n_room_on_char_first_app | 0.40 | 0.82 | 0.76 | 0.74 | 0.66 | 0.52 | 0.38 |
| room_at_frame | 0.50 | 1.00 | 1.00 | 0.94 | 1.00 | 0.84 | 0.70 |
| room_empty | 0.00 | 0.28 | 0.26 | 0.24 | 0.18 | 0.20 | 0.24 |
| room_on_char_final_app | 0.58 | 0.64 | 0.76 | 0.78 | 0.68 | 0.56 | 0.48 |
| room_on_char_first_app | 0.56 | 0.86 | 0.80 | 0.80 | 0.74 | 0.62 | 0.68 |
| rooms_visited | 0.48 | 0.30 | 0.04 | 0.42 | 0.08 | 0.08 | 0.14 |
| spend_alone | 0.00 | 0.08 | 0.10 | 0.18 | 0.20 | 0.22 | 0.28 |
| spend_together | 0.00 | 0.30 | 0.20 | 0.30 | 0.22 | 0.32 | 0.32 |
| steps_in_room | 0.36 | 0.32 | 0.35 | 0.42 | 0.32 | 0.21 | 0.19 |
| where_spend | 0.00 | 0.36 | 0.32 | 0.42 | 0.40 | 0.40 | 0.36 |
| who_spend | 0.00 | 0.48 | 0.44 | 0.50 | 0.44 | 0.50 | 0.44 |
| **ALL** | 0.17 | 0.64 | 0.60 | 0.67 | 0.60 | 0.60 | 0.57 |

Per-frame gate AUC per type (held out; "—" = evidence is every frame, nothing to rank):

| type | Qwen 7B L20 (seq8 train) | Qwen 3B L27 (same rows) | InternVL L21 (D4 protocol) | Gemma L27 (D4 protocol) | Qwen 7B L20 (D4 protocol) |
|---|---|---|---|---|---|
| char_at_frame | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| char_on_char_at_frame | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| char_on_char_final_app | 0.98 | 0.80 | 0.88 | 0.86 | 0.97 |
| char_on_char_first_app | 0.94 | 0.74 | 0.94 | 0.93 | 0.97 |
| crowd_count | 0.99 | 0.87 | 0.97 | 0.96 | 1.00 |
| crowded_room | 0.98 | 0.86 | 0.94 | 0.87 | 1.00 |
| final_app | 0.98 | 0.87 | 0.90 | 0.85 | 0.97 |
| first_app | 1.00 | 0.98 | 1.00 | 0.98 | 1.00 |
| first_at_room | 0.99 | 0.89 | 0.97 | 0.97 | 1.00 |
| last_at_room | 1.00 | 0.91 | 0.97 | 0.96 | 1.00 |
| n_char_at_frame | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| n_empty | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| n_room_on_char_final_app | 0.99 | 0.78 | 0.92 | 0.92 | 0.97 |
| n_room_on_char_first_app | 0.98 | 0.77 | 0.90 | 0.91 | 0.97 |
| room_at_frame | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 |
| room_on_char_final_app | 0.99 | 0.75 | 0.83 | 0.87 | 0.96 |
| room_on_char_first_app | 0.98 | 0.79 | 0.93 | 0.90 | 0.98 |
| steps_in_room | 1.00 | 0.79 | 0.93 | 0.92 | 1.00 |
| who_spend | 1.00 | 0.87 | 0.96 | 0.92 | 1.00 |
| room_empty, rooms_visited, spend_alone, spend_together, where_spend | — | — | — | — | — |
| **all** | 0.996 | 0.947 | 0.982 | 0.980 | 0.998 |

## 6. Gaps in the matrix

- MMReD has per-frame fits and the unfenced evidence-only read but no two-pass run, oracle or gated, on the official
  test splits (the only oracle-gated MMReD read is the 120-row batched-path parity check in `s0_proof`).
- HERBench and MINERVA have no in-domain trained gate deployed: HERBench by decision (action tasks never clear AUC 0.76
  at any layer or resolution), MINERVA because the union fit has no MINERVA labels.
- Gemma-3-12B and InternVL3.5-8B have oracle reads only in the one-forward fenced regime on VNBench, no two-pass and no
  trained gate anywhere; their MMReD per-frame fits exist.
- Qwen2.5-VL-3B: fits only, never deployed. Qwen2.5-VL-32B: reader only, over the 7B's scan and kept sets.

## Provenance

- VNBench 7B: `outputs/scaleup/vnbench/qwen2.5-vl-7b/s1_eval/native_mp151200/planted_N64/plain/20261010_234005_*`,
  `s4_method/native_mp151200/planted_N{8..128}/twopass_oracle/`, `twopass_fold{A,B}/`, `planted_N64/twopass_union/20261015_002739_*`,
  `s3_oracle/native_mp151200/planted_N64/gated/20261010_230049_*`, `s3_model/native_mp151200/planted_N64/gated_fold{A,B}/`;
  fits `s2_gate/fits/heldout_fit{A,B}.csv`, `union_5fold.csv`, `qlast_control_fold2_N16.csv`, `indomain_*_5fold.csv`.
- VNBench 32B: `outputs/scaleup/vnbench/qwen2.5-vl-32b/s4_method/native_mp151200/planted_N64/twopass_read7b_{oracle,folds}/`;
  circular `outputs/scaleup/vnbench4/qwen2.5-vl-{7b,32b}/s4_method/native_mp151200/uniform_N{64,256}/`.
- VNBench Gemma / InternVL: `outputs/scaleup/vnbench/gemma-3-12b/CURVES.md`, `outputs/scaleup/vnbench/internvl3.5-8b/CURVES_LETTERS.md`.
- VNBench 3B fits: `outputs/scaleup/vnbench/qwen2.5-vl-3b/s2_gate/fits/layers36_fold2_N16.csv`.
- HERBench 7B: `outputs/scaleup/herbench/qwen2.5-vl-7b/s1u_unit/{T,E_frame_lo,E_frame_hi}/`, `s1_eval/native_mp1003520/planted_N64/plain/20261015_020726_*`,
  `s4_method/native_mp1003520/planted_N64/twopass_{oracle,union}/`; fits `s2_fit/layers28_isolated_N16_mp1003520_5fold.csv`.
- HERBench InternVL / Gemma: `outputs/scaleup/herbench/{internvl3.5-8b,gemma-3-12b}/s1u_unit/{T,E_frame_lo,E_frame_hi}/`.
- MINERVA 7B: `outputs/scaleup/minerva/qwen2.5-vl-7b/s1_eval/native_mp1003520/planted_N64/plain/20261015_002120_*`,
  `s4_method/native_mp1003520/planted_N64/twopass_{oracle,union}/`; fits `s2_fit/planted_N16_5fold.csv`, `planted_N16_qlast_5fold.csv`.
- MMReD: `outputs/scaleup/mmred/{qwen2.5-vl-7b,internvl3.5-8b,gemma-3-12b}/s1u_unit/TABLE_seq{8,16}.md`; fits
  `outputs/diag/fits/layers28_seq8_train_5fold.csv` (7B L20), `layers36_3b_seq8_train_5fold.csv` (3B L27), `gate_d4_train.csv` (7B D4 protocol),
  `outputs/scaleup/mmred/{internvl3.5-8b,gemma-3-12b}/s4_fit/d4_fenced_qfirst_N8-16.csv`.
- Scripts: `outputs/_scratch/gate_sprint_1014/` has the sprint tools; the two one-off table scripts for this file
  (per-task accuracy over eval.csv sets; deployed-gate statistics with evidence = kept − false + missed) ran from the
  session scratchpad and are reproducible from the run dirs above.
