# MULTIFRAME — STATE (step log; brief: CAMPAIGN_BRIEF.md)

## 2026-12-15 16:44 — group opened; S1 / S2 on MMReD from stored runs (no job)

- Tal OK'd the new group ("yes new group") and asked what can be shown at the 2026-12-16 meeting. GPU cells L1-L4 are
  not authorised yet. Earlier steps of today (flip answers, the 8-epoch re-reads, the draft brief) are in
  `outputs/mechanism/STATE.md`.
- **S1 / S2 (MMReD):** `outputs/multiframe/stored/class_tables.py` (prototype; imports the helpers of
  `outputs/mechanism/e1_readers/e_tables.py`) -> `outputs/multiframe/stored/S1_S2_mmred.md`. Anchor met: class A and
  B rows of "frozen 7B, oracle sets" equal E1_E2_TABLES.md (0.826 .. 0.820, 0.782 .. 0.465).
- **S1, N = 8 -> 128 (class = mean of per-type accuracies):**

  | class | frozen, every frame | frozen, oracle sets | LoRA 8 ep, every frame | LoRA 8 ep, oracle sets |
  |---|---|---|---|---|
  | A one frame (7) | 0.606 -> 0.306 | 0.826 -> 0.820 | 0.932 -> 0.635 | 0.964 -> 0.953 |
  | B one of several decides (8) | 0.630 -> 0.282 | 0.782 -> 0.465 | 0.897 -> 0.547 | 0.921 -> 0.888 |
  | C all decide, count (3) | 0.367 -> 0.000 | 0.247 -> 0.007 | 0.742 -> 0.000 | 0.582 -> 0.009 |
  | D all decide, not a count (6) | 0.330 -> 0.147 | 0.407 -> 0.180 | 0.842 -> 0.453 | 0.850 -> 0.462 |

- **S2, by evidence frames shown (oracle sets; 1 / 2 / 3 / 4 / 5-8 / 9-16 / 17+):** frozen B 0.99 / 0.87 / 0.81 /
  0.74 / 0.63 / 0.55 / 0.52; frozen C 0.49 / 0.12 / 0.00 / 0.00 / 0.13 / 0.03 / 0.00; frozen D 1.00 / 0.96 / 0.89 /
  0.73 / 0.33 / 0.29 / 0.20. LoRA 8 ep: B 1.00 / 0.98 / 0.95 / 0.95 / 0.92 / 0.90 / 0.91; C 0.65 / 0.69 / 0.28 /
  0.52 / 0.21 / 0.05 / 0.00; D 1.00 / 1.00 / 0.96 / 0.98 / 0.90 / 0.80 / 0.59.
- **Reading:** (1) with the tuned reader the fall with N grows from A to D to C (0.30, 0.35, 0.39, 0.74); with the
  frozen reader floors hide the order. (2) Selection makes A flat and B nearly flat (tuned) and does nothing for C
  and D. (3) Class D does fall with the number of frames shown in the frozen reader, but later than counting (0.89
  at 3 frames against 0.00), and the tuned reader holds it at 0.90-1.00 up to 8 frames and 0.80 at 9-16; it falls
  to 0.59 only past the trained range (17+ frames; training videos have at most 16). So the part that no reader
  repairs inside its training range is counting; for class D the open failure is extrapolation in the number of
  frames. This cuts against "not counting-specific": reported to Tal.
- Limits: classes are confounded with type difficulty; class C frozen at 1 frame is 0.49 because `crowd_count` fails
  at every size (1 / 21 at one frame); small cells (class D at 1-4 frames: 22-31 rows, two types).
