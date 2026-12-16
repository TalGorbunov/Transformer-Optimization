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

## 2026-12-15 17:56 — S1 on real video and S3 (stored tables and pairs, no new job)

- **Branch note:** Tal merged PR #7 and the working tree has been on `master` since 2026-12-15 16:31 (his checkout
  and pull). Commits `bf2964f` and later are local commits on `master`, not pushed.
- **S1, VNBench + HERBench:** `outputs/multiframe/stored/class_tables_video.py` (prototype; parses the tracked
  tables `scaleup/vnbench/qwen2.5-vl-7b/s4_method/TWOPASS.md` and `mechanism/d1_herbench/D1_TABLES.md`) ->
  `outputs/multiframe/stored/S1_video.md`. Anchor met (class A plain = mean of the three ret_* rows: 0.98, 0.95).
  Frozen 7B, planted sampling, N = 8 -> 128:

  | dataset, class | every frame | oracle sets, re-read | gate sets, re-read |
  |---|---|---|---|
  | VNBench A retrieval (1 needle) | 0.98 -> 0.95 | 0.98 -> 0.98 | 0.97 -> 0.96 |
  | VNBench C counting (1-6 needles) | 0.79 -> 0.48 | 0.96 -> 0.92 | 0.95 -> 0.91 |
  | VNBench D ordering (4 needles) | 0.92 -> 0.66 | 0.99 -> 0.99 | 0.98 -> 0.98 |
  | HERBench D TSO (4 moments) | 0.56 -> 0.31 | 0.70 -> 0.69 | 0.56 -> 0.49 |
  | HERBench C AC (1 moment on most rows) | 0.69 -> 0.29 | 0.91 -> 0.82 | 0.45 -> 0.47 |

- **S1 verdict:** claim 1 holds on both video datasets (fall 0.03 in class A against 0.26-0.40 in C / D): not in
  the "changes the claim if" column. Claim 2 holds more strongly than the brief expected: on real video selection
  removes the whole fall in classes C and D too (VNBench ordering 0.99 flat, counting 0.90-0.96; the residue is
  `cnt_insert1` at 5-6 needles, 0.62-0.67, COUNT_AXIS). So with at most 4 evidence frames the frozen reader
  combines them once the distractors are gone; a failure to combine shows only on MMReD (frozen class D 0.73 at 4
  frames, 0.33 at 5-8; counting types from 2-3 frames) and on VNBench at 5-6 needles. "The standard fixes do not
  repair multi-frame questions" is false on VNBench for the gate + re-read.
- **S3:** `outputs/multiframe/stored/flip_answers_all.py` (prototype; imports `newest_finished_run` from
  `mechanism/count_axis/flip_answer_table.py`) -> `outputs/multiframe/stored/S3_flip_answers.md`. Every stored
  pair of M3 (MMReD) and M4 (VNBench), first-token answers, pooled over N. Anchor met (`steps_in_room` gated
  21 / 83, `crowd_count` gated 21 / 87 = the sums of FLIP_ANSWER.md).
  - MMReD, gated arm (only evidence visible), answer changed after a gold-changing edit: `char_at_frame` (A)
    150 / 150; `first_at_room` (B) 17 / 143; `steps_in_room` 21 / 83; `crowd_count` 21 / 87; `rooms_visited`
    1 / 109. Control edit: 0 on every type.
  - VNBench, plain arm, one needle replaced by a filler, among pairs answered right before: retrieval 80 / 100,
    71 / 100, 68 / 89 changed; counting `cnt_edit1` 35 / 72, `cnt_insert1` 19 / 46 (a reader that counts must
    change on every pair); ordering 26 / 97, 57 / 93, 30 / 63 (an order of three can still pick the option, so
    unchanged is not an error there). The VNBench gated arm is the fenced one-forward read, which answers the
    multi-needle tasks at 0.18-0.31 before any edit (the known fence cost): not informative for C / D.
  - Descriptive only (no band). Limits: first token, 4-option letters on VNBench (chance 0.25), 100 pairs a task.
- **Correction of FLIP_ANSWER.md (mechanism, count_axis):** its "right after" column scored `crowd_count` as
  gold + 1, but a `crowd_count` edit can lower the gold. The script now uses the stored margin on the second
  member's own gold. Changed cells: gated gold 1: 0 -> 3 of 10, gold 2: 0 -> 2 of 12; plain gold 1: 0 -> 3,
  gold 2: 0 -> 1. "Answer changed" and every `steps_in_room` cell are unchanged. What I told Tal ("1 -> 2: 4 of
  10, never to the right number") was wrong in its second half: to be corrected in chat.
- Still to do in stage 0: nothing. L1-L4 wait for Tal's OK. Queue: 358481 running; E3 re-reads 358655-58 pending
  (logged in `outputs/mechanism/STATE.md`).

## 2026-12-15 19:02 — L1 (evidence ladder): mini-plan proposed to Tal, NOTHING written or submitted

- **Tal:** "write the mini plan for the ladder". Also today: CLAUDE.md now says no code file (`.py`, `.sbatch`,
  `.sh`) is committed before Tal has gone over it.
- **Read for the plan (no file changed):** `experiments/evaluate.py` (`--kept-from`: one kept set per qid per run,
  read from the `qid` / `kept` columns of a csv; `correct` is scored against the OFFICIAL gold), `core/method.py`
  (`load_kept_sets`, `kept_sample`), `core/mmred.py` (`evidence_frames`, `recompute_answer`: None on a tie),
  `core/prompt.py` (`exact_match`; the prompt never states the number of frames), `sbatch/mechanism/chain.sbatch`
  + `sbatch/lib/run_chain.py` (one model load for many runs; a finished command is skipped on resubmit).
- **Row count (CPU, throwaway, nothing written):** seq 16 + 32 test, 17 multi-evidence types, prefix rungs
  j = 1, 2, 3, 4, 6, 8 with a defined gold on the sub-video, pooled over the two lengths: class B 767 / 691 / 604 /
  529 / 398 / 295; class C 265 / 248 / 224 / 205 / 177 / 154; class D 223 / 194 / 249 / 268 / 304 / 322. Class D
  loses many small prefixes to ties (377 of 600 rows at j = 1: `room_empty`, `spend_together`, `spend_alone`,
  `who_spend`, `where_spend`); B loses `last_at_room` rows with several occupants. Rows with every rung 1-4
  defined: B 491, C 205, D 111; every rung 1-8: B 240, C 154, D 67. Singles (evidence frame 2, 3, 4 alone): 3,016.
  Total 9,133 reads, 25,218 frames (2.8 per read): about 2 GPU-h at the measured 0.5-0.6 s per short read.
- **Proposed:** two prototypes under `outputs/multiframe/ladder/` (`build_ladder_kept.py`, `ladder_table.py`), one
  cell file `sbatch/multiframe/cells/l1_ladder.txt` for the unchanged chain runner; CPU checks -> smoke on `debug`
  -> two chain jobs (one per length). Nothing in `core/`, `experiments/`, `legacy/`. Waiting for Tal's OK.

## 2026-12-15 19:58 — comparison questions binned by the winner's lead (stored runs, no new job); literature searches started

- **Tal:** asked for the theory and the literature before the ladder; said yes to this re-binning and to a search for
  papers that explain or try to solve multi-frame aggregation, plus papers that document it (as HERBench does).
- **Prediction tested:** an average over frames keeps the order of totals, so a comparison question should depend on
  the winner's lead as a share of the frames shown (lead = |best total - runner-up total| / frames shown), not on
  the number of frames at a fixed lead.
- **Script** `outputs/multiframe/stored/margin_table.py` (prototype, not committed) -> `outputs/multiframe/stored/
  S2_margin.md`. Six comparison types, 1,500 test rows (N = 8..128), parity of the recomputed winner with the
  published answer 1,500 / 1,500. Anchor: the 1-4 frames row (only `who_spend` + `crowded_room` can have so few)
  is 99 / 109 = the sum of those types' 1-4 cells in S1_S2_mmred.md.
- **LoRA 8 ep (three seeds pooled), accuracy by frames shown x lead:**

  | frames shown | lead <= 0.10 | 0.10-0.20 | 0.20-0.40 | > 0.40 | all |
  |---|---|---|---|---|---|
  | 1-4 | - | - | 0.94 | 1.00 | 0.99 |
  | 5-8 | - | 0.71 | 0.93 | 0.98 | 0.83 |
  | 9-16 | 0.61 | 0.68 | 0.91 | 0.98 | 0.75 |
  | 17-32 | 0.45 | 0.62 | 0.80 | 1.00 | 0.58 |
  | 33+ | 0.40 | 0.47 | 0.73 | (3 rows) | 0.44 |

  Inside the training range (at most 16 frames) the columns are flat (0.94 / 0.93 / 0.91; 1.00 / 0.98 / 0.98;
  0.71 / 0.68) and the rows are steep: the lead decides, the number of frames does not. Past 16 frames a frame
  effect appears at small leads (0.91 -> 0.80 -> 0.73; 0.61 -> 0.45 -> 0.40). The fall of the "all" column
  (0.99 -> 0.44) is mostly composition: long videos have small leads (rows with lead <= 0.10: 0 of 1,221 up to 8
  frames, 1,050 of 1,500 at 33+).
- **Frozen 7B, oracle sets:** questions that ask for the most: lead > 0.40: 0.95 / 0.85 / 0.58 / 0.64 at 1-4 / 5-8 /
  9-16 / 17-32 frames; lead 0.20-0.40: 0.71 / 0.37 / 0.55 / 0.46 / 0.38; lead <= 0.20: 0.17-0.31 at every size
  (chance is about 0.17-0.20). Questions that ask for the least: 0.00-0.16 in every cell (62 / 614): the frozen
  reader cannot answer "least" at any size or lead (as in the gap test of 2026-09-28).
- **Reading:** class D is a resolution problem (can the reader tell two totals apart at a given relative lead), not
  a frames-count problem, inside the training range; the tuned reader resolves leads of 0.2 and above. Counting
  (class C) needs the total itself and stays broken. Limits: cells mix types (two gated types at small sizes, the
  four whole-video types from 8 frames up); the LoRA whole-video cells are every-frame reads; pooled seeds are not
  independent rows.
- **Literature:** two search subagents running (explanations; solutions), reports to `outputs/multiframe/lit/`. A
  third (papers that document the failure, benchmark side) starts when one of them ends (at most 2 at a time).

## 2026-12-15 20:19 — literature searches done; merged map written

- Three search subagents (at most two at a time), web only, no code run: reports
  `outputs/multiframe/lit/SEARCH_explain_2026-12-15.md` (44 queries, 35 papers), `SEARCH_solve_2026-12-15.md`
  (56 queries), `SEARCH_document_2026-12-15.md` (47 queries, 35 papers). Merged map for the 2026-12-16 meeting:
  `docs/LIT_MULTIFRAME_2026-12-15.md`.
- **Not verified against PDFs:** every number came through a fetch summariser (first ~100k characters of the arXiv
  HTML), several entries are abstract-only.
- **Headlines:** the failure is widely documented (counting and ordering the lowest cells; accuracy falls with the
  number of evidence items; an evidence-only residue on visual input, none on text); six schools of explanation
  with no agreement; selection and agents leave counting flat, trained state / masks give in-domain gains, nothing
  is shown to extrapolate. No paper found with accuracy against the number of evidence frames, distractors removed,
  split by answer function, in a video model, with a causal test. Nearest: Low Frequency Trap (2608.06361), Das et
  al. (2601.07812), Targeted Retrieval (2609.38958, text). To read in full: Counting Events, Not Seeing Them
  (2611.09949), MassVID (2612.10261), Seeing but Not Speaking (2612.16174), Map the Flow (2510.13251).
- No documenting paper separates "cannot read each evidence frame" from "reads each, cannot combine": the singles
  of the proposed ladder (L1) are that control.

## 2026-12-15 20:30 — meeting brief republished with a multi-frame literature section (Tal's request)

- **Tal:** "add a section about this to the evidence dilution brief and add the tables you listed from the searches
  with hyper links to the papers". This is his explicit OK for this one artifact edit.
- **Changed in** `outputs/mechanism/meeting_2026-12-16/meeting_brief.html`: new section 8 "Multi-frame papers" (three
  tables: what is reported / six explanations / what the fixes repair; four cards), a link style, the nav entry,
  Decisions and Appendix renumbered 9 and 10, a footer note. Nothing else touched. Copy of version 1 kept in the
  session scratchpad.
- **Links:** 32 arXiv ids checked by a fetch subagent against the papers' titles: 32 match. VECTOR (benchmark) and
  MECoT (method) are one paper (2512.08979); its numbers were confirmed in the HTML tables (two levels, 4 and 8
  events). The other numbers stay unchecked against PDFs, and the section says so.
- **Published:** https://claude.ai/artifact/DcYqshiXwzetd7j5eYgThq, version 2.
- **Recommendation given to Tal (his decision, for the meeting):** frame the paper as a decomposition: part 1
  dilution by other frames (share law, removed by selection); part 2 what is left with only the evidence in view,
  by what the answer needs (one frame / a comparison / a count). Not to claim "standard fixes fail on aggregation".

## 2026-12-15 20:45 — R1 (ratio against scale on comparison questions): mini-plan proposed to Tal, NOTHING written or submitted

- **Tal:** wants an experiment with results for the 2026-12-16 meeting that shows causally why part two happens
  ("attention averages: an average keeps which total is largest but loses the total itself").
- **Already stored for the "loses the total" half:** M1 (each evidence frame's share about 1 / k behind the gate),
  M3 (one added evidence frame moves the answer state by count^-0.66 / -0.71 behind the gate; a sum predicts 0), flip
  answers (first evidence frame moves the answer 19 / 19, later ones 2 / 64).
- **Missing half, proposed cell R1:** on the six comparison types, read half-size subsets of a question's evidence
  frames that keep the published winner: `same` (lead share within 0.03 of the full set), `low` and `high` (the
  smallest and the largest lead share found among 1,500 seeded random halves, at least 0.20 apart). Scale test:
  full against `same` (ratio fixed, totals halved). Ratio test: `low` against `high` (same number of frames).
  An average predicts full = same and low < high; a noisy sum predicts full > same.
- **Row count (CPU, throwaway, nothing written):** seq 16 test: scale test 102 rows, ratio test 184 (mean lead 0.16
  against 0.61, 7.3 frames); seq 32: 124 and 207 (0.10 against 0.54, 13.6 frames). About 1,000 short reads per
  reader. The full-set reads are stored (frozen oracle ladder; 8-epoch LoRA O19 + every-frame runs).
- **Proposed files:** prototypes `outputs/multiframe/ratio/build_ratio_kept.py` and `ratio_table.py`; cell file
  `sbatch/multiframe/cells/r1_ratio.txt` for the unchanged chain runner (frozen 7B); the 8-epoch LoRA (seed 0)
  through the unchanged `sbatch/mechanism/e1_lora_reread.sbatch` with `KEPT_ROOT` / `FAMILIES="same low high"`.
  Smoke on `debug`, then two jobs, under 2 GPU-h. Waiting for Tal's OK.

## 2026-12-15 20:55 — R1: Tal's OK ("if its really under 2 gpu hours we can even launch it on the debug partition"); files written, smokes: before

- Tal also said he did not understand the experiment: to be explained again in chat with a worked example.
- **Written (none committed; code waits for Tal's review):** `outputs/multiframe/ratio/build_ratio_kept.py`
  (prototype), `sbatch/multiframe/cells/r1_ratio.txt` (six `evaluate.py --two-pass --arm plain --kept-from` lines for
  the unchanged chain runner; needs `KEPT_ROOT`).
- **Kept files built (CPU, seed 0, 1,500 draws):** `outputs/multiframe/ratio/kept/{same,low,high}/seq_len_{16,32}.csv`.
  seq 16: same 102 rows (lead share 0.302, full set 0.301), low / high 183 rows (0.163 / 0.621; full 0.246); seq 32:
  same 124 (0.195 / 0.195), low / high 209 (0.101 / 0.537; full 0.173). Every sub-video's answer recomputed with
  `core.mmred.recompute_answer` equals the published answer (the script exits otherwise). 1,010 reads per reader.
- **Smokes (2 usable questions per type, kept under `outputs/_scratch/multiframe_r1/kept`):** frozen 7B through the
  chain on `debug` (`--time=00:45:00`), dry-run read: six commands `python -u experiments/evaluate.py --dataset mmred
  --split test --arm plain --two-pass --max-seq-tokens 60000 --config seq_len_<N> --backbone qwen2.5-vl-7b --kept-from
  <kept>/<family>/seq_len_<N>.csv --output outputs/_scratch/multiframe_r1/runs/q7b_free/<family>/seq_len_<N>`; the
  8-epoch LoRA (seed 0) through `sbatch/mechanism/e1_lora_reread.sbatch` on `2h_2g` (`--time=00:45:00`,
  `FAMILIES=same NLIST=16`). Pass: every run finishes, parse_fail 0, `correct` filled.
- **Submitted 2026-12-15 20:56:** **358787** `r1_smoke_7b` (`sbatch -p debug --qos=debug --nodes=1 --time=00:45:00 --export=ALL
  sbatch/mechanism/chain.sbatch`, env `COMMANDS=sbatch/multiframe/cells/r1_ratio.txt KEPT_ROOT=outputs/_scratch/
  multiframe_r1/kept OUT_BASE=outputs/_scratch/multiframe_r1/runs MMRED_SPLITS="seq_len_16_test seq_len_32_test"`;
  n305) and **358788** `r1_smoke_lora` (`-p a100-public,l40s-public --qos=2h_2g --time=00:45:00`, env `ADAPTER=
  outputs/mechanism/b1_lora/train_ep8/seed0/20261210_150955_paper_nofence_none/adapter SEED=0 FAMILIES=same NLIST=16
  KEPT_ROOT=<smoke kept> OUTPUT_ROOT=outputs/_scratch/multiframe_r1/runs/lora_8ep_seed0`; n322). Both started at
  once. The adapter is the one job 358021 read. Verdict: running.

## 2026-12-15 21:04 — R1 smokes GREEN (358787, 358788); full runs: before

- **358787 `r1_smoke_7b`: COMPLETED, 00:06:35, n305, exit 0, CHAIN PASSED 6 / 6.** Six runs under
  `outputs/_scratch/multiframe_r1/runs/q7b_free/<family>/seq_len_<N>/`, 7-12 rows each, parse_fail 0, gold_mismatch 0.
- **358788 `r1_smoke_lora`: COMPLETED, 00:04:39, n322, exit 0, cells failed 0.** `outputs/_scratch/multiframe_r1/runs/
  lora_8ep_seed0/same/seq_len_16_test/20261215_205622_faithful_twopass_kept-from/`, 8 rows, parse_fail 0.
- Smoke accuracies are on 7-12 rows and are NOT results.
- **Full runs, to submit now** (dry-run read first): frozen 7B = the chain over `sbatch/multiframe/cells/r1_ratio.txt`
  with `KEPT_ROOT=outputs/multiframe/ratio/kept OUT_BASE=outputs/multiframe/ratio/runs` on `debug` (Tal's OK),
  `--time=01:30:00`; 8-epoch LoRA seed 0 = `e1_lora_reread.sbatch` with `FAMILIES="same low high" NLIST="16 32"
  OUTPUT_ROOT=outputs/multiframe/ratio/runs/lora_8ep_seed0` on `2h_2g` (3 free slots), `--time=01:30:00`.
  1,010 reads per reader. Pass: 6 finished runs per reader, parse_fail 0. Bands: full set against `same` within
  0.05 (tuned reader, seq 16); `high` above `low` by at least 0.15. Changes the claim if: `same` falls below
  the full set by as much as `low` does, or `low` = `high`.
- **Submitted 2026-12-15 21:05:** **358795** `r1_ratio_7b` (`-p debug --qos=debug --nodes=1 --time=01:30:00`, chain, n305) and
  **358796** `r1_ratio_lora` (`-p a100-public,l40s-public --qos=2h_2g --nodes=1 --time=01:30:00`, n313); both started
  at once. Run dirs `outputs/multiframe/ratio/runs/{q7b_free/<family>/seq_len_<N>,lora_8ep_seed0/<family>/
  seq_len_<N>_test}/`. Table script written: `outputs/multiframe/ratio/ratio_table.py` (prototype). Verdict: running.

## 2026-12-15 21:55 — R1: frozen job done, tuned reader at seq 16 done (seq 32 still running); partial result; brief version 3

- **358795 `r1_ratio_7b`: COMPLETED, 00:39:24, n305 (debug), exit 0, CHAIN PASSED 6 / 6.** `verify_submit.sh` PASS on
  both jobs. Run dirs `outputs/multiframe/ratio/runs/q7b_free/{same,low,high}/seq_len_{16,32}/<stamp>_faithful_
  twopass_kept-from/`. 358796 `r1_ratio_lora` (n313): its three seq 16 cells are finished, seq 32 running.
- **Tuned reader (8 epochs, seed 0), seq 16** (`ratio_table.py`, paired by question; 95 % paired bootstrap):
  scale test, 102 questions: full set 0.775, same-ratio half 0.814, half - full +0.039 [-0.029, +0.108] (only
  full right 5, only half right 9). Ratio test, 183 questions: low-lead half 0.732, high-lead half 0.945,
  +0.213 [+0.153, +0.279] (only low right 2, only high right 41); asks-most +0.219, asks-least +0.200.
- **Frozen 7B:** scale test, asks-most: seq 16 0.444 -> 0.556 (+0.111 [-0.016, +0.238], 63 questions), seq 32
  0.387 -> 0.413 (+0.027 [-0.067, +0.120], 75). Ratio test, asks-most: seq 16 0.383 -> 0.688 (+0.305 [+0.219,
  +0.391], 128), seq 32 0.389 -> 0.576 (+0.187 [+0.111, +0.271], 144). Asks-least: 0.05-0.11 in every condition.
- **Verdict so far (seq 16, the cell inside the tuned reader's training range):** both bands met (|half - full|
  within 0.05; high - low at least 0.15); not in the "changes the claim if" column. Halving every total at a fixed
  proportion costs nothing; the proportion at a fixed number of frames moves accuracy by 0.21. Limits: MMReD only,
  one seed, subsets found by random search (the conditions differ in which frames are shown, not only in the lead).
- **Brief:** Tal: "add these results to the brief". New section 9 "Proportions test" in
  `outputs/mechanism/meeting_2026-12-16/meeting_brief.html` (example table, the two result tables, three cards),
  Decisions / Appendix renumbered 10 / 11. Published as version 3 of
  https://claude.ai/artifact/DcYqshiXwzetd7j5eYgThq. The tuned reader's seq 32 row is marked as still running.

## 2026-12-15 22:11 — R1 with seeds 1 and 2 of the tuned reader (Tal: "launch the seeds"): before

- Same kept files (`outputs/multiframe/ratio/kept`), same wrapper (`sbatch/mechanism/e1_lora_reread.sbatch`,
  `FAMILIES="same low high" NLIST="16 32"`), adapters `b1_lora/train_ep8/seed1/20261210_151152_paper_nofence_none/
  adapter` and `seed2/20261210_112709_paper_nofence_none/adapter`, output roots `outputs/multiframe/ratio/runs/
  lora_8ep_seed{1,2}`. Every regular GPU is allocated (preflight 21:56): seed 1 goes to `debug` (one running job
  per user), seed 2 to `2h_2g` over all partitions; `--time=02:00:00` (the seed-0 job needs more than an hour).
  Pass: 6 finished runs per seed, parse_fail 0. Bands as for seed 0.
- **Submitted 2026-12-15 22:12:** **358863** `r1_ratio_lora_s1` (`-p debug --qos=debug --nodes=1 --time=02:00:00`, n305) and
  **358864** `r1_ratio_lora_s2` (`-p l40s-public,a100-public,l40s-shared,rtx6k-shared --exclude=n317 --qos=2h_2g
  --nodes=1 --time=02:00:00`, n313); both started at once. Verdict: running.

## 2026-12-15 22:12 — R1 seed 0 complete (358796): after; brief version 4; steering test (R2): mini-plan proposed, NOTHING written

- **358796 `r1_ratio_lora`: COMPLETED, 01:03:49, n313, exit 0, cells failed 0;** 6 runs under
  `outputs/multiframe/ratio/runs/lora_8ep_seed0/{same,low,high}/seq_len_{16,32}_test/`, parse_fail 0, row counts =
  the kept files (102 / 183 / 183; 124 / 209 / 209). Table: `outputs/multiframe/ratio/R1_RATIO.md` (anchor met).
- **Tuned reader, seq 32:** scale test 124 questions: full set 0.629, same-ratio half 0.645, +0.016 [-0.056,
  +0.089] (the full set here is up to 32 frames, beyond the trained range). Ratio test 209 questions: low 0.584,
  high 0.957, +0.373 [+0.301, +0.440] (only low right 1, only high right 79).
- **R1 verdict (seed 0 + frozen):** bands met at both lengths; not in the "changes the claim if" column. Brief
  section 9 completed with the two seq 32 rows: version 4 of https://claude.ai/artifact/DcYqshiXwzetd7j5eYgThq.
- **R2, attention steering (Tal: "yes write the steering mini plan that can finish tonight"):** plan in chat,
  waiting for his OK before any code. Frozen 7B, plain read of the full video; a finite bias +log B on the image
  tokens of the runner-up's frames, for the query rows after the last frame, through the existing mask hook
  (`core.method.dense_forward(mask=...)`, no change to `core/`). Readout: first-token logits over the answer
  vocabulary (the flip probe's helpers). Prediction: the answer flips to the runner-up where the weighted totals
  tie. CPU count (throwaway): `where_spend` + `who_spend` questions that ask for the most, with a clean
  runner-up: 35 at seq 8, 54 at seq 16; predicted flip boost median 2.0 / 1.75, at most 4 on 91-94 %.

## 2026-12-15 22:22 — R2 (attention steering): Tal's OK ("yes go ahead and run it on debug"); files written, smoke: before

- **Written (none committed; code waits for Tal's review):** `outputs/multiframe/steer/steer_probe.py` (prototype;
  uses `core.method.dense_forward(mask=...)`, `core.backbones.base.blocks / image_spans`, the probe helpers of
  `experiments/_diag_common.py`; nothing changed in `core/` or `experiments/`), cell file
  `sbatch/multiframe/cells/r2_steer.txt` (two commands, seq 8 and 16, one model load).
- **Scope widened from the plan in one way:** all six comparison types that ask for the most are steered with the
  same weighted-total rule (the plan named `where_spend` and `who_spend`); they are reported apart.
- **CPU check of the planning half (no model):** usable questions seq 8: 66 (`where_spend` 19, `spend_alone` 13,
  `room_empty` 10, `crowded_room` 8, `who_spend` 8, `spend_together` 8); seq 16: 126 (28 / 24 / 16 / 24 / 19 /
  15). Predicted flip boost: median 2.0, at most 9.0; the overtaker is the runner-up on every question. 13 forwards
  per question (mask-free, 8 boosts of the runner-up's frames, 4 of the winner's): about 2,500 forwards.
- **Smoke:** chain, `STEER_LIMIT=2`, `OUT_BASE=outputs/_scratch/multiframe_r2`, 30 minutes. `debug` holds the
  seed-1 job (one running job per user), so the smoke goes to `2h_2g` over the regular partitions. Pass: both
  commands finish, the anchor line agrees on every smoke question, the boosted rows are not all identical.

## 2026-12-15 22:32 — R2 smoke GREEN (358867); full run: before

- **358867 `r2_smoke`: COMPLETED, 00:08:27, n307 (A100, 2h_2g), exit 0, CHAIN PASSED 2 / 2.** Run dirs
  `outputs/_scratch/multiframe_r2/seq_len_{8,16}/<stamp>_358867/`: 12 questions each (2 per type), skipped 0.
- **Anchor:** the zero-boost masked forward gives the mask-free answer on 12 / 12 (seq 8) and 11 / 12 (seq 16).
  The two forwards use different attention kernels; their answer logits differ by at most 0.20 (median 0.06-0.08).
  The one mismatch (qid 0005650, `crowded_room`) is a near tie between the winner and a third room (19.64 against
  19.52 on the winner; the third room passes it by a hair). Counted as a pass with this note; the full run reports
  the agreement again.
- **Smoke behaviour (24 questions, NOT a result):** the table script runs; boosting the runner-up's frames moves
  answers from the winner to the runner-up as the boost grows and never to a third candidate; boosting the
  winner's frames keeps the winner.
- **Full run, to submit now:** chain over `sbatch/multiframe/cells/r2_steer.txt`, `STEER_LIMIT=1000
  OUT_BASE=outputs/multiframe/steer/runs MMRED_SPLITS="seq_len_8_test seq_len_16_test"`, 192 questions x 13
  forwards (about 0.8 s each in the smoke): about 45 minutes. `debug` still holds the seed-1 job (one running job
  per user), so it goes to `2h_2g` (one GPU of the two-GPU cap is free), `--time=01:30:00`. Bands (questions right
  at the start): at least 0.70 flip to the runner-up by boost 16; rank correlation of measured with predicted flip
  point at least 0.4; at most 0.05 flip under the control boost. Changes the claim if: fewer than 0.30 flip, the
  flip point is unrelated to the prediction, or most flips go to a third candidate.
- **Submitted 2026-12-15 22:32:** **358874** `r2_steer` (`-p l40s-public,a100-public,l40s-shared,rtx6k-shared --exclude=n317
  --qos=2h_2g --nodes=1 --time=01:30:00 --export=ALL sbatch/mechanism/chain.sbatch`; n306, started at once). Table
  script written: `outputs/multiframe/steer/steer_table.py` (prototype). Verdict: running.

## 2026-12-15 23:21 — R1 seeds 1 and 2 done (358863, 358864): after

- **358863 `r1_ratio_lora_s1`: COMPLETED, 01:05:47, n305 (debug), exit 0; 358864 `r1_ratio_lora_s2`: COMPLETED,
  01:03:10, n313, exit 0.** `verify_submit.sh` PASS on both; cells failed 0; 6 runs per seed under
  `outputs/multiframe/ratio/runs/lora_8ep_seed{1,2}/`, parse_fail 0, row counts = the kept files.
- `ratio_table.py` extended to the three seeds (side-by-side section + one section per seed); `R1_RATIO.md`
  regenerated. Tuned reader, all questions, seed 0 / 1 / 2:

  | test | N | rows | seed 0 | seed 1 | seed 2 | mean difference |
  |---|---|---|---|---|---|---|
  | full set -> same-ratio half | 16 | 102 | 0.775 -> 0.814 | 0.873 -> 0.892 | 0.775 -> 0.794 | +0.026 |
  | full set -> same-ratio half | 32 | 124 | 0.629 -> 0.645 | 0.621 -> 0.613 | 0.573 -> 0.629 | +0.022 |
  | low-lead half -> high-lead half | 16 | 183 | 0.732 -> 0.945 | 0.798 -> 0.984 | 0.743 -> 0.978 | +0.211 |
  | low-lead half -> high-lead half | 32 | 209 | 0.584 -> 0.957 | 0.569 -> 0.967 | 0.560 -> 0.919 | +0.376 |

  Per seed, the scale difference's 95 % interval holds zero in all six cells (largest +0.056 [-0.016, +0.129]);
  the ratio difference's interval is above +0.13 in all six.
- **R1 verdict (three seeds + frozen): bands met in every cell; not in the "changes the claim if" column.** The
  one-seed limit is removed. Brief section 9 still shows seed 0 and says "one seed": an update is proposed to Tal,
  not made (artifact rule).
- 358874 (R2 steering) still running.

## 2026-12-15 23:30 — R2 steering done (358874): after. ONE BAND FAILED, IN THE "CHANGES THE CLAIM IF" COLUMN: stopped, reported to Tal

- **358874 `r2_steer`: COMPLETED, 00:55:22, n306 (A100, 2h_2g), exit 0, CHAIN PASSED 2 / 2;** `verify_submit.sh`
  PASS. Run dirs `outputs/multiframe/steer/runs/seq_len_8/20261215_223515_358874` (66 questions) and
  `seq_len_16/20261215_224923_358874` (126), skipped 0. Table `outputs/multiframe/steer/R2_STEER.md`
  (`steer_table.py`). **Anchor met:** boost 1 against the mask-free forward, same answer on 189 / 192 (0.984).
- **What held (frozen 7B, questions answered right at boost 1):**
  - `where_spend` (each frame counts for one room; 23 questions): boosting the runner-up's frames, share answering
    the runner-up at boost 1.5 / 2 / 3 / 4 / 8 / 16 = 0.30 / 0.43 / 0.65 / 0.74 / 0.87 / 0.91 (21 / 23); a third
    candidate at most 1 / 23; mean margin +2.73 -> -4.12. Control direction (boost the winner's frames): winner
    kept 23 / 23 at every boost, margin +2.73 -> +6.20.
  - `who_spend`: 14 / 16 flip to the runner-up by boost 16, 1 to a third; control keeps 15 / 16.
  - Every `where_spend` / `who_spend` question, right or wrong at the start (74): the margin falls with the
    runner-up boost on 74 / 74 and rises with the winner boost on 71 / 74.
- **What failed:**
  - **Flip point against the prediction (band: rank correlation at least 0.4):** `where_spend` -0.33 (21
    questions), all six types +0.02 (55). The median measured / predicted ratio is near one (0.90 / 1.22), but
    question by question the flip point does not follow the frame-count tie point. This is the "flip point is
    unrelated to the prediction" row of the "changes the claim if" column.
  - All six types pooled: 0.68 flip to the runner-up by boost 16 (band 0.70), 0.11 to a third, and the control
    boost flips 0.15 (band 0.05). The misses are `room_empty` and `spend_alone`, where one frame counts for
    several candidates (0 / 9 and 8 / 15 to the runner-up; control keeps 6 / 9 and 7 / 15).
- **Exploratory (one-off, from steer.csv; not a table of record):** the measured flip point follows the model's own
  starting margin (rank correlation 0.91 on `where_spend`, 0.76 with `who_spend`, 0.50 on all six), and that
  starting margin is unrelated to the frame-count prediction (0.16 over all 47 `where_spend` questions).
- **Verdict:** attention to a candidate's frames causally moves that candidate's answer score, in the predicted
  direction and with a dose response, on the two types where a frame counts for one candidate. The quantitative
  claim "the frozen model's answer is an equal-weight average over frames, so the balance point is the ratio of
  frame totals" is NOT supported: the frozen model's margin does not track the frame totals to begin with. Stopped
  here (rule: a cell in its "changes the claim if" column is reported, not continued). Nothing added to the brief.
- Limits: 23 + 16 questions carry the flip result; one model; the boost acts at every layer and head.

## 2026-12-16: S4, one swapped frame's influence against the count (stored runs, no GPU)

- **Asked by Tal:** is the k problem dilution too, and is there a plot of one frame's influence against k on the
  answer state and on the output logit. No such plot existed (`fig3_influence.png` is against N); the fit against
  the count was already in `outputs/mechanism/m3/ALPHA_N8-128_gated.md` (gated exponent in the count +0.66
  `steps_in_room`, +0.71 `crowd_count`, N held). I had told Tal this was unchecked; corrected in chat.
- **Done:** `outputs/multiframe/stored/influence_by_count.py` (prototype, uncommitted, for Tal's review) ->
  `S4_influence_by_count.png` and `S4_influence_by_count.md`. Source: the five M3 swap runs (jobs 346249, 346250,
  346253), frozen 7B, layer 20 answer position, pooled over N = 8..128. **Anchor met:** gated answer changes 21 / 83
  (`steps_in_room`) and 21 / 87 (`crowd_count`), the gated rows of `S3_flip_answers.md`.
- **Result (gated = evidence frames only):** median state change at count 0 / 1 / 2 / 3-4 / 5-8 / 9-16 / 17+ =
  38.6 / 14.2 / 10.8 / 7.4 / 4.1 / 2.5 / 1.9 (`steps_in_room`), 51.8 / 15.1 / 10.8 / 8.1 / 4.9 / 2.9 / 2.4
  (`crowd_count`); slower than 1 / count. Logit change 7.56 / 2.60 / 1.59 / 0.93 / 1.28 and 6.60 / 2.45 / 0.63 /
  0.63 / 0.55 (counts 0 to 8). The answer changes on 19 / 19 at count 0 and on 2 / 64 at count 1 and above
  (`steps_in_room`); `crowd_count` 9 / 10 at count 0, 12 / 77 above.
- **Reading:** one frame's influence does fall among the evidence frames, but the frozen model's answer does not
  follow the swap even at counts 1 and 2, where the influence is still large. Shrinking influence is not what
  breaks the count.
- Limits: the count is the gold answer, a stand-in for the number of evidence frames; 10 to 37 pairs per point; the
  logit readout is first-token, so rows exist for counts 0 to 9 only; frozen model only. Nothing added to the brief.
- **S4 extended at Tal's request (same day): a baseline in the logit panel.** "Gap the gold answer must close" =
  median |logit(gold) - best other logit| before the swap, divided by sqrt(2) (a change of norm d moves the
  difference of two logits by at most d * sqrt(2), so a change below the line cannot close the gap). Gated arm,
  count 0 / 1 / 2 / 3-4 / 5-8: `steps_in_room` change 7.56 / 2.60 / 1.59 / 0.93 / 1.28 against gap 0.29 / 1.31 /
  2.21 / 2.67 / 4.17, pairs above the line 19 / 19, 9 / 11, 7 / 13, 3 / 16, 3 / 24; `crowd_count` change 6.60 /
  2.45 / 0.63 / 0.63 / 0.55 against gap 0.14 / 0.71 / 2.38 / 4.04 / 7.17, pairs above 10 / 10, 10 / 10, 0 / 12,
  0 / 23, 0 / 28. The change is above the line at counts 0 and 1 only; from 2 the change falls and the gap grows.
  At count 1 on `steps_in_room` 9 / 11 pairs are above the line and the answer changes on 0 / 11. Limits: the line
  is a necessary size, not a sufficient one; where the model is wrong before the swap the line is the gold's
  distance from winning, and the answer can still move between two wrong counts on a smaller change (`crowd_count`
  5 / 28 at 5-8). Plot shows the baseline for the gated arm; the table has both arms.
- **One-off from the same logits.csv (not a table of record), asked by Tal's "is it dilution" question:** what the
  frozen model answers before the swap, by gold count. Gated (evidence frames only): `steps_in_room` answers "1" on
  63 / 64 pairs with gold 1 to 8 (the other one answers 3 at gold 3); `crowd_count` answers 0 or 1 on 77 / 77 pairs
  with gold 1 to 9 ("1" on 46, "0" on 31). Plain: `steps_in_room` mean answer rises 1.36 -> 3.00 over gold 1 -> 8
  (3 to 13 pairs per gold). The growing gap of S4 is therefore a fixed answer under a rising gold, not a slowly
  rising undercount.
- **Correction to the entry above (same day, after Tal's "I don't remember it just answering 1"):** the 63 / 64 is the
  M3 swap runs' evidence-only arm, a single masked forward (fence + gate), not the method's packed re-read. One-off
  from the stored oracle re-read (`outputs/scaleup/mmred/qwen2.5-vl-7b/s4_method/seq_len_*_test/twopass_oracle`,
  N = 8..128 pooled), frozen 7B: `steps_in_room` with gold 2 or more (172 rows) answers "1" on 92, "2" on 34, "4"
  on 16; gold 1 is 18 / 18. `crowd_count` with gold 1 or more (231 rows) answers "0" on 214 and "1" on 17,
  including 20 / 21 "0" where a single evidence frame is read. I had told Tal the re-read "shows a similar pattern";
  it is weaker for `steps_in_room` (about half "1") and a different failure for `crowd_count` (the predicate is
  not recognised on one frame). Told Tal.
- **Tal's hypothesis (not tested): dilution inside the frame** (irrelevant tokens of the other rooms). For it:
  `crowd_count` already fails on one evidence frame. Against it as the general cause: `steps_in_room` is 18 / 18 on
  one frame and breaks at two; the 32B and the tuned readers count on the same frames; on VNBench with oracle sets
  the subtitle-on-video needle (`cnt_edit1`) is 1.00 up to 5 needles while the whole-frame needle (`cnt_insert1`)
  is 0.85 to 0.96 up to 4. Confound in MMReD against VNBench: multiple choice against exact match.
- **Meeting brief, version 5 (2026-12-16, at Tal's request):** appendix gains "HERBench, 3 tasks" (TSO / AC / FAM by
  length, switching with the page's reading buttons: standard, gate + re-read, perfect selection). Numbers are the
  page's existing `HB` values, checked against `outputs/mechanism/d1_herbench/D1_TABLES.md` (gate = G_all). Footer
  dated. Nothing else changed: section 9 still carries seed 0 only, R2 and S4 are not in the brief.
- **One-off, asked by Tal ("is the frozen model just not calibrated, and can it be fixed without fine-tuning"); stored
  runs, no GPU, not a table of record.** `who_spend` behind oracle sets (evidence frames only), N = 8..128 pooled,
  candidates' totals from `margin_table.py::totals_of`:

  | reader | asks "most": correct | asks "least": correct | asks "least": answers the largest |
  |---|---|---|---|
  | 7B, free readout (`s4_method/.../twopass_oracle`) | 77 / 127 (0.61) | 3 / 123 (0.02) | 48 / 113 |
  | 7B, constrained readout (`e1_readers/q7b_constrained/O19`) | 73 / 127 (0.57) | 2 / 123 (0.02) | 51 / 113 |
  | 32B, constrained (`e1_readers/q32b_constrained/O19`) | 83 / 127 (0.65) | 17 / 123 (0.14) | 43 / 113 |
  | LoRA 8 ep, seed 0 (`e1_readers/lora_8ep/seed0/O19`) | 91 / 127 (0.72) | 70 / 123 (0.57) | 6 / 113 |

  All six comparison types, frozen 7B free readout, N = 8..32, unique largest and smallest: asked "least" it answers
  the largest on 90 / 319 and the smallest on 28; asked "most" the largest on 62 / 209.
- **Reading:** the readout format changes nothing; the frozen model ignores the word "least" (it answers the largest
  about as often as when asked "most"); on `who_spend` most of the tuned reader's gain is on "least" (0.02 -> 0.57),
  and little on "most" (0.61 -> 0.72). Limits: one question type for the reader comparison (the other comparison
  types are whole-video and were not re-read with these readers), one LoRA seed. Told Tal; nothing in the brief.
