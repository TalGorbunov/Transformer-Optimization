# SCALEUP — STATE (append-only, newest last)

## [2026-09-23] Campaign created on branch `theory-2` from the approved plan (Claude; approved by Tal 2026-09-23) — no code, nothing run
- Source: `docs/SCALEUP_2026-09-23.md` (live copy of `~/.claude/plans/sorry-i-forgot-to-valiant-lake.md`).
  Brief = `CAMPAIGN_BRIEF.md`; index = `INDEX.md` (every cell family "not run").
- Facts verified today (they shape the design): HERBench lite_v2 = 1,971 Q / 68 videos / 12 tasks,
  explicit evidence timestamps in `metadata_json` for 11 tasks (RLPC = "All"), three timestamp formats,
  AC true_count = 1 for 115/144, letter prior C 26 %; videos 34.3 GB in 4 tar parts, no train split.
  MINERVA = 1,285 (DeepMind) / 1,341 (lmms) Q, ~190 videos, 5-way MCQ, timestamps only inside
  `reasoning` (99.6 %, ~4 per Q), Listening (131) needs ASR, lmms Lance mirror 8.85 GB / 197 videos.
  transformers 4.57.6 has native InternVL / Gemma3 / Mistral3 / Qwen3VL classes; `.venv` has no video
  decoder and no lance; only Qwen2.5-VL-7B weights on disk; `/rg` 138 G free (97 %); home 140/300 G.
  July HERBench-lite AC work (144 Q) is in `docs/archive/RESULTS_pre_fencing.md:2342-2430`; its videos are gone.
- Decisions (Tal): backbones InternVL3.5-8B-HF + Gemma-3-12B-it; no closed-model rows; `av` + `pylance`
  installs; videos kept on `/rg`; 50 rows/task; stage 2 (per-block evidence classification) before the method.
- Execution order: data seam + Qwen backbone spec (no behaviour change) → GPU refactor proof →
  `prepare_video.py` + videoqa/mcq → S1–S3 on Qwen (HERBench, then MINERVA) → InternVL S4 → Gemma S4 → S5 → S6.
- No job submitted. No GPU hour spent. No RESULTS.md entry.

## [2026-09-23] S0 code: step 1 drafted (seams + evaluate.py), CPU tests green; refactor-proof jobs submitted (Tal: "run jobs while I review")
- Code (uncommitted, Tal reviewing): `core/data/`, `core/backbones/`, `core/prompt.py` (ARMS, system_prompt=), `core/model.py`
  (wrappers over the Qwen spec; `get_rope_index_fn` walks PEFT/`.model` wrappers), `core/fence.py` (`reset_positions` over
  any leading shape; `greedy_decode(passthrough_keys=)`), `core/constants.py` (TURN_END), `experiments/evaluate.py`
  (`--dataset --backbone --protocol --n-frames --arm`). Tests: 11 files green incl. legacy/v1 parity; new
  `tests/test_data.py` (7), `tests/test_backbones.py` (7), `test_fence.py::test_reset_positions_leading_shapes`.
- 159294 (C2 p2) FAILED: `get_rope_index` looked up on the PEFT-wrapped model (PeftModel.model = the OUTER model);
  fixed in `core/model.py` + evaluate passes the pre-wrap model; regression test added. Resubmitted as 159297.
- **159297 C2 p2 port check = 44/50 = 0.880 [0.780, 0.960]** vs anchor 45/50: one row moved (qid 0004694, gold 5,
  legacy 5 -> now 6); 49/50 rows identical -> PASS within the gate's 1-2 row tolerance (same class as C1 port's 3 rows).
  First C2 gate run ever; the fenced path (`bb.fenced_setup` + `greedy_decode`) is exercised through the seams.
  Run: `outputs/scaleup/mmred/qwen2.5-vl-7b/s0_proof/c2_p2_N8/20260923_201335_pc-p2/` (+ `port_check_diff.txt`).
- 159293 C1 faithful N=8 (target 618/1200 = 0.515): running on n314.
- Local symlink `checkpoints/sft_fenced_hf_adapter` was missing (README row exists); recreated (relative link).
- **159293 C1 faithful N=8 through the seams = 618/1200 = 0.515 [0.487, 0.543]** — the anchor (156676) exactly at the count; per row 16 flips (8 up / 8 down) and 25 raw-text diffs of 1200 = bf16 drift between the two runs (different nodes/GPU types; the plain arm is model.generate, untouched by the seams). Evaluate-side refactor proof PASS (C1 + C2). D4 half waits for the gate_capture port.

## [2026-09-23 evening] Video seam + prep drafted; HERBench data landing; D4 proof submitted (Tal: pip allowed, continue while reviewing)
- Installed into `.venv`: `av` 18.1.0, `pylance` 12.0.0 (torch 2.8.0 / transformers 4.57.6 untouched; all tests re-run green).
- Code (uncommitted): `core/data/mcq.py` (verbatim ports of HERBench `_format_prompt`/`extract_answer_choice` and lmms-eval MINERVA
  `doc_to_text`/`_extract_choice_letter`), `core/data/videoqa.py` (parsers for every HERBench timestamp format + the MINERVA trace regex,
  POOL=256 official grid nested across N, `planted` / `uniform` composition, `VideoMCQ` + `HERBench` + `Minerva` specs, registered),
  `core/prompt.py` (`system_prompt=None` = no system turn; `answer_text=`), `experiments/prepare_video.py` (rows / videos / frames / tar /
  verify), `sbatch/prepare_video.sbatch`, `sbatch/lib/common.sh:stage_video`, `experiments/gate_capture.py` + `gate_fit.py` ported to the
  seams (`--dataset/--backbone`, `group` array, `--group-by group` default, balanced accuracy), `sbatch/{evaluate,gate_capture}.sbatch`
  gain DATASET/BACKBONE/PROTOCOL/N/ARM knobs. Tests: `tests/test_data_videoqa.py` (11) green; 12 CPU test files green.
- Data: `data/herbench_v2 -> /rg/shocher_prj/lab_data/herbench/lite_v2`, `data/minerva -> /rg/shocher_prj/lab_data/minerva/lmms_v1`.
  HERBench rows: 1,971 / 68 videos; per task k = AC 1.80 (max 11), ASII 5, FAM/FOM 4, SVA/TSO 4, MEGL 2.03, MPDR 2.82, AG* 1, RLPC = all.
  MINERVA rows: 1,207 kept (Listening 134 dropped), 197 videos; evidence parsed for all but 4 rows (kind none); counting k mean 4–5.
  HERBench tar parts 00–03 (34.3 GB) downloaded to /rg in 7 min; job 159358 (4h_0g) = sha256 + stream-extract + 256-frame pools +
  evidence frames + tar + verify. MINERVA blobs (8.85 GB) fetching on the login node (`lmms_v1/fetch_videos.log`).
- D4 half of the refactor proof: gate_capture fenced_qfirst seq_len_16 train (50/qtype) through the seams, to be compared per frame
  with `outputs/diag/gate/N16_train/fenced_qfirst/` (2026-09-22) and refit with the N8 capture (anchor L20 0.975 / AUC 0.998).

## [2026-09-28] Proof closed on the capture side; HERBench wave on Qwen submitted (Tal: "do all those")
- D4 capture through the seams (159361): 19,200 frames, same (qid, frame) keys as the 09-22 capture; cosine mean 0.99996 / 0.99980 /
  0.99981 at L12 / L20 / L24 (min 0.9938), labels identical. Refit (N8 old + N16 new, by qid) = job 164391; reference fit = 164392.
- HERBench prep: 159358 TIMEOUT after OOM kills (decoder held all frames of a video in memory; 8 workers x 1408^2 > 16G) — fixed by
  streaming frames to disk; resume job 160327 finished in 2:35. `verify_report.txt`: planted samples 1,653 / 1,820 / 1,823 / 1,823 / 1,823
  at N = 8 / 16 / 32 / 64 / 128 (skipped: RLPC kind=all 148; k > N/2 170 at N=8, 3 at N=16).
- Smokes (1 row per task): s1 qfirst 4/10 @N8, 6/11 @N16; s2 fenced_qfirst 80 / 176 frames captured. Both clean.
- Wave (13 jobs, 50 rows/task, planted; comparability row = uniform N=16 plain on ALL rows): 164375-164379, 164381-164383, 164385,
  164387-164390. Four jobs of the first submission (164374, 164380, 164384, 164386) were cancelled before start: they came from the
  wave script before its patch (per-task cap on the comparability row; 48G instead of 96G on the h200) and were resubmitted.
- The wave jobs read frames from /rg (NFS), not the NVMe: the cell wrapper's STAGE knob collided with common.sh's staging switch.
  Results unaffected; wrapper fixed (STAGE_DATA) for later waves.
- MINERVA: 58/197 videos on disk; the hf:// blob fetch was ~6 min/video and the local table download broke at 248 MB. A retrying
  chain is running from the login node (`~/hf_fetch.log`). InternVL3.5-8B (2.9/17 GB) and Gemma-3-12B (3.7/24 GB) follow in the same chain.
- New: `sbatch/gate_fit.sbatch`, `experiments/backbone_probe.py` + `sbatch/backbone_probe.sbatch` (job 164393).
- **D4 refit PASS (164391 vs 164392):** L12 0.8945 / 0.9666, **L20 0.9768 / 0.9979**, L24 0.9686 / 0.9965 (acc / AUC, held out by qid, n=7,144) against the reference fit on the two 09-22 captures 0.8922 / 0.9651, 0.9745 / 0.9978, 0.9692 / 0.9964. The refactor proof is closed on all three cells.
- **S1 comparability row (164387):** HERBench lite_v2, uniform N=16, plain, all 1,971 rows = **0.461 [0.440, 0.484]**, parse_fail 0. Per task: AGBI 0.874, ASII 0.779, AGLT 0.725, AGAR 0.688, AC 0.597, FOM 0.560, FAM 0.557, SVA 0.351, MPDR 0.327, RLPC 0.257, MEGL 0.216, TSO 0.191. Predicted-letter distribution follows the gold one (no letter collapse). Not comparable to the paper's 0.359 (full set, different difficulty); in the band of the lite_v2 third-party rows (0.46–0.48 for other 8B models).
- MINERVA prep done (164445): 194/197 videos; 3 truncated blobs in the mirror (19 rows) skipped as no_pool. Planted N=8 usable rows 952, uniform 1,188.
- Backbone specs written (`core/backbones/{internvl,gemma3}.py`) from the probe; fence extended (separator-aware blocks, bidirectional image squares, per-layer-type masks with the sliding window in reset-position space). Smokes v1: InternVL runs but thinks (7/12 rows cut inside <think> at 24 tokens) -> `assistant_prefix` = empty think block (PROTOCOL CHOICE, awaiting Tal's confirmation); Gemma failed on the slow tokenizer (sentencepiece) -> default processor. Smokes v2 = 164452-164455.
- **Backbone smokes, MMReD seq_len_8 test, 24 rows (pipeline checks, not results):** InternVL3.5-8B with the non-thinking prefix: plain 7/24, gated 11/24, parse_ok 24/24 (164452/53). Gemma-3-12B: the spec load left the non-quantized modules in float16 -> NaN logits, pads, 0/24 (164454); diagnosis 164458 (bf16: finite logits, 3/3 correct, 11.7 GB) -> `torch_dtype="bfloat16"` in the spec; after the fix plain 7/24 (164460), gated 12/24 (164461). Also fixed: `greedy_decode` pads per-token inputs (token_type_ids) as the sequence grows. 4-bit Gemma is usable; no fallback model needed.
- Gotcha: jobs of the same user on one node share `$TMPDIR/mmred`; a finishing job's cleanup removed the staged frames under a running one (164457). Use STAGE=0 for short jobs until stage_split uses a per-job directory.

## [2026-09-29 00:40] HERBench x Qwen wave complete (`planted`); first per-block evidence numbers; protocol correction `isolated`
- S1 frozen ladder (50 rows/task): plain 0.598 / 0.583 / 0.555 / 0.555 / 0.538; qfirst 0.529 / 0.462 / 0.344 / 0.267 / 0.173 (N=8…128).
  qfirst @128 per-row: pred 'C' 311/532, empty-parse 138/532 (free-text captions such as "The man Y walks past the camera."), all tasks <= chance.
- S3 oracle gate: 0.467 / 0.491 / 0.491 / 0.487 / 0.492 — N-invariant. Level below plain: open (fence cost on a frozen model vs tasks that need
  context beyond the annotated frames); read per task after the isolated re-run.
- S2 fits (gate_fit --folds 5 --group-by group --train-n 8 16; test = held-out videos at every N): fenced_qfirst AUC 0.628 / 0.743 / 0.741 at
  L12 / L20 / L24 (bal 0.59 / 0.66 / 0.66); qfirst 0.757 / 0.809 / 0.620 (sd 0.09 at L24). MMReD anchor at L20: 0.977 / 0.998.
  Per task (fenced L20 AUC, N=8 -> 128): TSO 0.93 -> 0.91, SVA 0.91 -> 0.91, ASII 0.72 -> 0.73, FAM 0.69 -> 0.71, FOM 0.75 -> 0.70, AC 0.74 -> 0.69,
  AGLT 0.60 -> 0.57, AGAR 0.58 -> 0.55, AGBI 0.55 -> 0.53, MEGL 0.55 -> 0.55, MPDR 0.55 -> 0.52. qfirst: ASII 0.92, FOM 0.91, FAM 0.89 (position
  confound: evidence moments cluster in time), TSO 0.87 -> 0.65, SVA 0.90 -> 0.59 (decays with N).
- DESIGN FLAW FOUND (mine): under `planted` the fillers keep their margin from the planted frame's TIME, not from the evidence INTERVAL; for
  presence-interval evidence (AG*, MEGL, MPDR) fillers inside the interval show the person and are labelled 0. New protocol `isolated` (fillers
  outside every evidence interval +- margin); identical frames for point evidence. Usable rows under isolated: 1,607 @N8 … 1,668 @N128
  (too-few-fillers skips 46 … 155). Re-run for AGAR AGBI AGLT MEGL MPDR TSO SVA = jobs 164567–164578 (STAGE_DATA=0).
- gate_fit: + `--folds`, `--train-n`, position-only baseline (pseudo-layer POS: cubic in relative frame index, per task) — fit 164579.
  A first fenced fit (164556) was cancelled before output: its glob also matched the 09-25 smoke captures.

## [2026-09-29 evening] Resolution error found; protocol corrected; batched fenced path built and proven (Tal: "do all those")
- ERROR (mine): frames were stored at 512 px long side; the benchmark's frame-based code feeds the video's own resolution (Qwen: 2,691
  tokens for a 1080p frame vs our 180). Every HERBench number of 09-28/29 is a "512 px" row: not the paper's protocol, not evidence about
  perception. Details + decisions: `docs/SCALEUP_2026-09-23.md`, addendum 2026-09-29.
- Isolated-protocol fits (164624-26), 512 px frames: person tasks stay near chance (fenced L20 AUC AGAR 0.57, AGBI 0.60, AGLT 0.57; blind 0.52-0.53;
  POS 0.58-0.68) while oracle-gated QA on them is 0.72-0.90. Facts behind it: all person tasks are WildTrack (1920x1080 crowd scene, 14 videos,
  one location); at 512x288 a described person is ~15x40 px; 31-50 evidence frames per task vs 3,584 features. Ordering tasks lose accuracy under
  the fence (TSO 0.62 -> 0.30 at N=8): the position reset removes temporal order from the read.
- Native frames extracted (frame set `native`): HERBench 68 videos (164899), MINERVA 194 (164900; mirror videos are 360p/480p).
- `core/fastpath.py` (batched fenced path) + `--fast` in evaluate / gate_capture; `--frame-set`, `--max-pixels`; loader default = uniform + native.
  CPU parity (tiny random Qwen2.5-VL, float32): slots 1e-8, logits 3e-7, identical tokens (gated / ungated, both layouts, chunked, known-gate skip).
  GPU parity on MMReD N=8 gated, 120 rows: dense 0.592 = batched 0.592, correctness identical 120/120, 5.7 min vs 15 min; captures N=16 cosine
  0.99986 at L20 (min 0.994) — the same drift as dense-vs-dense across GPU types.
- Native smokes 164935-37 (1 row per task), then the wave `sbatch/scaleup_submit_native.sh herbench qwen2.5-vl-7b all` (13 jobs).
- Batched path on InternVL3.5 (non-thinking; Tal confirmed the mode 2026-09-29): GPU, MMReD N=8 gated, 120 rows: dense 0.467 vs batched 0.442, raw identical 115/120, correctness identical 117/120. Exact parity on a tiny random InternVL in float32 (3 configurations: gated, ungated chunked, paper layout with the last frame hidden): slot states 2e-8, logits 3e-7, identical tokens. The GPU differences are numerical (bf16, different SDPA kernels with and without a mask), not structural.
- Native wave submitted 2026-09-29 (HERBench x Qwen 164939-51; InternVL x MMReD 164952-58; MINERVA reference row 164965 + smoke 164966).
- **InternVL3.5-8B on MMReD (non-thinking):** frozen paper layout 0.561 @N=8, 0.478 @N=16 (Qwen 0.515 / 0.415). Per-block evidence probe, D4 protocol: fenced_qfirst peaks at L21 (depth 0.58): acc 0.928, AUC 0.982; question-blind fenced_qlast at chance on all five layers. The MMReD pattern (evidence readable at the block's end token only when the block sees the question) reproduces on a second backbone with a different vision tower, a different language model generation and 1-D positions; the readout is somewhat weaker than Qwen's 0.977 / 0.998.
- **MINERVA reference row (164965):** Qwen, uniform N=32, plain, native, 1,188 rows = **0.325 [0.299, 0.351]**, parse_fail 0. Per skill: object recognition 0.397, reading 0.390, cause and effect 0.367, situational 0.367, numerical 0.314, event occurrence 0.296, counting 0.290, temporal 0.286, spatial 0.255, counterfactual 0.129 (n=31), state changes 0.467 (n=15), goal 0.286 (n=14). Predicted letters skew to E (304) and away from A (141) while gold is near-uniform. In the band of the published 7B rows at 32 frames (0.29-0.32, all RL fine-tunes of the same backbone).
- HERBench native, first complete cell: plain uniform N=8 uncapped 312/582 = 0.536 (caps: 1 MP 0.522, 151,200 px 0.519).
- **Gemma-3-12B on MMReD:** frozen paper layout N=8 0.472. Per-block evidence probe (D4 protocol): fenced_qfirst peaks at L27 (depth 0.56): acc 0.921, AUC 0.980; question-blind control at chance on all five layers. Third backbone, first non-Qwen language model: same pattern. First fit attempt crashed at L41 (`Input X contains NaN`): one Gemma dimension exceeds float16 in the stored capture (17,416 / 19,200 frames at N=16); gate_fit now reads inf as +-65504. TODO after the running wave: clip in gate_capture before the float16 cast.
- **Three-backbone table, MMReD, fenced question-first, best layer (acc / AUC):** Qwen2.5-VL-7B L20 0.977 / 0.998; InternVL3.5-8B L21 0.928 / 0.982; Gemma-3-12B L27 0.921 / 0.980. Question-blind: chance on all three. Peak depth 0.71 / 0.58 / 0.56 of the stack.

## [2026-09-30] Native-resolution probe at uniform N=16 (fits 165141-44): person tasks still near chance; two measurement problems found
- Gemma MMReD N=16 plain 0.388. Three-backbone frozen ladder N=8 -> 16: InternVL 0.561 -> 0.478, Qwen 0.515 -> 0.415, Gemma 0.472 -> 0.388 (drop 0.08-0.10 each).
- HERBench, Qwen, uniform N=16, native uncapped, fenced, L20, 5-fold by video (816 frames per task, 50 questions):
  AGAR 0.623 (blind 0.581, POS 0.464) · AGBI 0.580 (0.524, 0.293) · AGLT 0.554 (0.527, 0.481) · MEGL 0.587 (0.592, 0.470) · MPDR 0.568 (0.561, 0.398) ·
  TSO 0.576 (0.519, 0.539) · SVA 0.568 (0.514, 0.534). 1 MP cap: same picture. Resolution did not rescue the person tasks (512 px isolated: 0.57-0.60).
- PROBLEM 1 (label rule): under uniform sampling at N=16 frames are ~9 s apart and `uniform_labels` accepts +-min(2 s, half spacing); for 1 s trailer shots
  most labelled frames show a different shot -> TSO/SVA fall from 0.91 (planted, exact frames) to 0.57. Fix after the wave: inside-the-interval only.
- PROBLEM 2 (power): point-evidence tasks have 1-2.4 % positives at N=16 (8-20 frames per task) -> ASII / FAM / FOM / AC rows unreadable; pooled "all"
  AUC (0.83; POS 0.87; blind 0.79) only reflects per-task base rates (RLPC 100 %, MPDR 53 %, AC 1 %).
- Clean resolution A/B submitted: isolated protocol, native uncapped, N=16, batched captures, interval tasks, up to 200 rows per task, both arms.
- Unfenced interim (582 rows): plain N=8 native 0.536 / 1 MP 0.522 / 151,200 px 0.519; qfirst small cap 0.455 -> 0.292 -> 0.163 -> 0.220 at N=8..64.
  Oracle gate batched: native 0.409 / 0.411 / 0.448 (84 rows too_long at N=32); 1 MP 0.405 / 0.414 / 0.423 / 0.456 (78 too_long at N=64).
- **Oracle gate, batched, uniform, 1 MP cap (164951), 415 rows common to every N:** 0.427 / 0.436 / 0.429 / 0.455 / 0.467 / 0.506 at N=8…256; mean kept frames
  0.6 / 1.2 / 2.3 / 3.9 / 6.3 / 10.6; rows with no evidence in view 226 / 163 / 114 / 58 / 20 / 5; read tokens 870 … 12,400. Per task N=8 -> 256:
  AC 0.08 -> 0.48, FAM 0.36 -> 0.56, FOM 0.32 -> 0.48; AGAR / AGBI / AGLT flat at 0.74-0.94; ASII 0.70 -> 0.66; SVA 0.38 -> 0.28; TSO 0.16 -> 0.26.
- **TEXT-ONLY ANSWERABILITY (from the same run, N=8, rows where the gate kept no frame):** AGAR 1.00 (n=5), AGBI 0.92 (12), ASII 0.68 (44), AGLT 0.67 (12),
  FAM 0.38 (45), FOM 0.29 (42), SVA 0.20 (5), TSO 0.15 (13), AC 0.04 (46). The person tasks and ASII are largely answerable from the question + options
  alone by this model: they are not needle tasks in practice, which explains the near-chance evidence probe on them. Evidence-dependent tasks = AC, FAM, FOM
  (and, by the planted probe, TSO / SVA). TODO after the wave: a no-frame arm on ALL rows (needs a `--gate blind` option in evaluate.py).
- **Clean resolution A/B (165286/87): isolated protocol, N=16, fenced, L20, 5-fold by video, native vs 512 px** — TSO 0.931 vs 0.888, SVA 0.895 vs 0.903,
  AGAR 0.541 vs 0.539 (n=496 frames), AGBI 0.626 vs 0.595, AGLT 0.646 vs 0.570, MEGL 0.558 vs 0.478, MPDR 0.564 vs 0.517. Question-blind at native 0.53-0.57.
  Resolution adds 0-8 points on the person / multi-person tasks and leaves them near chance; the trailer shot tasks are ~0.9 at both. Combined with the
  text-only answerability of AGAR / AGBI / AGLT, the per-block probe's weakness on those tasks is not a resolution or perception failure to chase.
- Oracle gate native uncapped (164950) completed: 0.409 / 0.411 / 0.448 / 0.473 / 0.480 / 0.510 on 582 / 582 / 498 / 450 / 406 / 363 rows — same shape and end
  point as the 1 MP cap; full resolution buys nothing here and drops more rows at the read limit -> 1 MP is the operating point on HERBench.
- Unfenced 1 MP ladders: plain 0.522 / 0.531 / 0.517, qfirst 0.393 / 0.402 / 0.419 at N=8 / 16 / 32 (32 = the context limit at 1 MP).

## [2026-09-30 11:00] Wave collected; readout comparison (stage 2b) built and submitted (Tal: "yeah do that")
- Native wave complete except the 1 MP capture chains (164947/164949, on their last cell N=256, ~96 s/row). New numbers:
  THE PAPER'S ROW at full resolution (164939) = **938/1971 = 0.476 [0.453, 0.499]** (512 px row was 0.461); per task AGBI 0.943, AGAR 0.938,
  ASII 0.831, AGLT 0.791, FOM 0.597, FAM 0.582, AC 0.514, MPDR 0.327, SVA 0.317, MEGL 0.242, TSO 0.237, RLPC 0.223; evidence in view 75.5 %.
  Small-cap ladders (582 rows, N=8..256): plain 0.519 / 0.500 / 0.510 / 0.512 / 0.521 / 0.510 (flat to 256); qfirst 0.455 / 0.292 / 0.163 / 0.220 / 0.172 / 0.141.
  Matched 415-row table (1 MP, unfenced N=8/16/32 vs oracle gate N=8..256) computed from the eval csvs; AC unfenced 0.74 / 0.60 / 0.42 is the "1" prior.
- Results artifact (tables, no codenames): https://claude.ai/artifact/HaqnXheV3rABZGVzG6u9CD (Tal: do not edit for now).
- Verdict given to Tal: the method can work on AC / FAM / FOM (evidence tasks) and cannot on the text-answerable, ordering and multi-person tasks;
  the decisive unknown is a gate good enough at N=256 (1-4 % positives) — the linear slot probe (AUC ~0.7) is not.
- Stage 2b (readout comparison) built: `core/fastpath.py` gains `pool_layers` (mean of the block's image-token states) and a per-block
  yes/no JUDGE (`judge_ids` + `judge_vocab`: [prefix + block t] + instruction + assistant opener, batched over blocks; logits of the first
  answer token at the yes/no ids). Parity test added (`tests/test_fastpath.py::test_judge_and_pooled_states_parity`: judge == the dense
  one-frame prompt question/frame/instruction for every block; pooled == dense; chunked == unchunked; the read is untouched) — 12/12 green.
  `gate_capture.py --pool --judge TEXT` stores P and J; `gate_fit.py --features slot|pool|both`, `--per-task-fold`, JUDGE pseudo-layer
  (training-free, scored on the same held-out folds), and operating-point metrics precision / recall@spec95 / recall@spec99 in the CSV.
  Wrapper knobs POOL / JUDGE in `sbatch/scaleup_cells.sbatch` (run dir suffix `_pool_judge`).
- Judge instruction (after the frame, same user turn): "Does this frame contain evidence needed to answer the question above? Answer yes or no."
  Smoke 165370 (1 row/task, N=16): 80 frames, J finite, all scores < 0 (the judge says "no" to every frame; the ranking is what the fit reads).
- Submitted (HERBench, Qwen, uniform, native frames, 1 MP, batched, fenced_qfirst, slot + pooled + judge in ONE pass):
  165371 N=64 AC FAM FOM TSO SVA x150 (12h_4g) · 165372 N=256 AC FAM FOM x150 (24h_1g, ~13 h) · 165373 N=256 TSO SVA x100 (12h_4g) ·
  165374 isolated N=64 AC FAM FOM x150 (exact evidence frames; 24h_1g). Fits on the finished full-res captures N=16+64 (164946/48): 165375-77.

## [2026-10-06] UNIT baseline planned and built (Tal approved the plan; branch `theory-2`): per-unit perception before more datasets / backbones
- Question (Tal): before scaling the method up, where is the baseline of how well the model perceives ONE evidence unit by itself, given
  that resolution may be too low and an action is temporal (one frame is not enough)? Plan: `docs/UNIT_BASELINE_2026-10-06.md`
  (live copy of `~/.claude/plans/ok-lets-take-a-stateful-axolotl.md`). Decisions (Tal, AskUserQuestion): first wave = Qwen x HERBench
  + the MMReD anchor; UNFENCED only (clip-blocks in the fence = the first method cell afterwards, not here); video-mode input deferred.
- Three regimes, all through the model's own output (task- and model-generic: question + gold + evidence timestamps; generation /
  first-token logits only): **T** text-only (no frames) · **E(U)** evidence-only (the k annotated units, no fillers, official layout,
  accuracy by k) · **D(U)** per-unit yes/no (one unit + bare question + the stage-2b judge line; hard negatives = the grid 2 s after the
  interval, easy = a seeded grid >= 5 s from every interval; position-free). Unit sweep U = {frame, clip3_d1, clip5_d1, clip5_d2,
  clip9_d2} x {lo, hi} where lo / hi are the backbone's OWN resolution modes (Qwen max_pixels 151,200 / 1,003,520; InternVL one tile /
  dynamic tiling; Gemma one tile / pan-and-scan). Derived per task: perception wall = max_U E - T; resolution gain; temporal gain;
  fence cost = E(frame hi) - oracle gate (exists); retrieval room = max_U E - official row (exists). Stop rule for SCALEUP replaces the
  S2-AUC one: max_U E - T not above the CI -> perception wall, no method cell; text-answerable tasks (T >= 0.6) excluded as such.
- **Stage-2b readouts of 2026-09-30, never written up until now** (`s2_fit/readouts_*.csv`; Qwen, fenced_qfirst, 1 MP, 5-fold by video;
  JUDGE = the model's own yes/no on the single frame in-fence, POS = position only, slot = linear probe L24):
  uniform N=64 (pos rate 1-10 %): AC JUDGE 0.786 / slot 0.772 / POS 0.536 · FAM 0.685 / 0.692 / **POS 0.811** · FOM 0.625 / 0.682 / **POS 0.767** ·
  TSO 0.700 / 0.634 / 0.528 · SVA 0.677 / 0.618 / 0.513 (AUC). JUDGE recall@spec95 / precision@spec95: AC 0.325 / 0.067, FAM 0.177 / 0.070,
  FOM 0.178 / 0.075, TSO 0.285 / 0.382, SVA 0.262 / 0.364. uniform N=256 trailers: JUDGE TSO 0.810, SVA 0.809 (slot 0.755 / 0.753; POS 0.49-0.50);
  recall@spec99 0.236 / 0.182. isolated N=64 (exact evidence frames): JUDGE AC 0.836 (rec@spec95 0.403, prec 0.189), FAM 0.747, FOM 0.664;
  POS FAM 0.853, FOM 0.803 (evidence clusters in time). Pooled image-token features are below the slot everywhere; 165372 (N=256 AC/FAM/FOM)
  FAILED on a missing pool frame after 200 rows (no capture). Reading: the single 1 MP frame is a weak unit for the HD-EPIC action tasks
  even for the model's own judgement, and FAM / FOM are position-confounded under uniform sampling -> the per-unit baseline must be
  position-free (one unit alone) and must vary the unit (clips) — exactly what this campaign measures.
- Code (uncommitted, Tal reviews): `core/data/videoqa.py` (unit grid `unit_grid` / `negative_centres` / `plan_units`, protocol
  `evidence_<unit>`, `units()`, MAX_UNIT_FRAMES = 48 with fallback clip9_d2 -> clip5_d2 -> clip3_d1 -> frame), `core/data/base.py`
  (`evidence_only`, `units`, `bare_question`, `evidence_strata` = accuracy by k), `core/data/mmred.py` (strata), `core/backbones/base.py`
  (`BackboneSpec.res_modes`, `set_resolution`) + the three specs, `experiments/prepare_video.py --stage units verify_units --qids-file`,
  `experiments/evaluate.py --no-frames | --unit | --res`, NEW `experiments/unit_judge.py`, `sbatch/unit_baseline.sbatch` (REGIME=T|E|D,
  UNITS chained) + `sbatch/unit_submit.sh`, `sbatch/lib/splits/qids_herbench_native582.txt` (the 582 rows of the 09-29 native wave,
  identical across its S1 / S3 cells). Tests: 15 files green incl. new `tests/test_unit_judge.py` (tiny random Qwen) and the unit-grid /
  evidence-protocol / zero-frame / resolution-mode tests. Fence and fastpath untouched. The stale +-2 s `uniform_labels` rule is NOT fixed here.
- Unit plan simulated on the 582 rows with the real pool durations (CPU, no decode): 532 rows with evidence, 1,516 positive units,
  36,237 frames to decode (~11 GB native). Per task pos / hard / easy: AC 92 / 88 / 92, ASII 250 / 179 / 250, FAM 200 / 163 / 200,
  FOM 200 / 165 / 200, TSO 200 / 200 / 200, SVA 200 / 200 / 200, MEGL 99 / 77 / 81, MPDR 143 / 93 / 119, AGAR 32 / 31 / 29, AGBI 50 / 50 / 49,
  AGLT 50 / 49 / 46 (hard negatives drop when occurrences are < 6 s apart; easy ones when a presence interval covers the clip).
  Trailer shots are ~1 s: their grids hold 3 frames (TSO 171/200, SVA 181/200), so clip5 / clip9 = clip3 there. Fallbacks at 48 frames:
  only AC rows with k >= 6 (clip9_d2 -> clip5_d2 on 6 rows; 2 rows to clip3_d1).
- Pre-registered bands (plan §expectations): T ~ 1.0 / 0.9 / 0.7 / 0.7 on AGAR / AGBI / AGLT / ASII, <= 0.2 on AC k=1, FAM, FOM, TSO, SVA;
  E(frame hi) AC k=1 >= 0.6, FAM / FOM 0.5-0.7, TSO / SVA >= 0.7 and far above the oracle gate; clips +0.03-0.10 on HD-EPIC actions, ~0 on
  trailers; lo -> hi <= 0.05; D(frame hi) AUROC ~0.8 on AC, clips ~0.9, hard << easy. MMReD: wall = aggregation, not perception.
- W0 smoke submitted: job 170555 (`prepare_video.sbatch`, 4h_0g, `--stage units verify_units --limit 1 --qids-file ...`, one video).
  Full extraction follows the smoke; every GPU cell (T / E / D on HERBench, the MMReD anchor) waits for Tal's OK (`sbatch/unit_submit.sh`).
- W0 smoke 170555 COMPLETED (one 720p trailer: 10 questions, 560 frames in 10 s, verify clean: 0 missing, 0 hard inside interval+margin,
  0 easy < 5 s; 3-frame grids on the 1 s shots as designed). Full extraction for the 582 rows = job 170561 (4h_0g, 04:00:00, resumable).
- **W0 DONE (170561, 7 min 19 s on 4h_0g):** `data/herbench_v2/units_native/` = 532 questions, 1,516 positive units, 1,384 hard + 1,513 easy
  negatives, 12.35 GB (frames 1408x1408 HD-EPIC / 1920x1080 WildTrack + trailers, ~95-400 KB each); `verify_report_units.txt` clean and every
  per-task count equals the CPU simulation above. Loader check: `evidence_frame_test` 532 rows (1.0 frame per unit), `evidence_clip5_d1_test`
  (mean frames/row by task as planned), `evidence_clip9_d2_test` falls back only on the k >= 6 AC rows. The wave is ready:
  `bash sbatch/unit_submit.sh herbench qwen2.5-vl-7b all` + `... mmred ... all` — awaiting Tal's OK.
- **Tal (2026-10-06): "i approve everything you can work autonomously for now."** Wave submitted the same hour: smokes 170566 (HERBench
  T/E/D, 1 row per task, frame + clip9_d2 @hi, 2h_2g, -> outputs/_scratch/unit_smoke/) and 170567 (MMReD T/E/D, 1 row per qtype); HERBench
  170568 T · 170569 E frame@lo · 170570 E frame/clip3_d1/clip5_d1 @hi · 170571 E clip5_d2/clip9_d2 @hi · 170572 D frame@lo · 170573 D
  frame/clip3_d1 @hi · 170574 D clip5_d1/clip5_d2 @hi · 170575 D clip9_d2 @hi; MMReD 170576-78 (T/E/D seq_len_8) · 170579-81 (seq_len_16).
  Every GPU was busy at submission (all pending on Priority). Incident: the wave script's QOS popper ran in a $(subshell), so 8 jobs landed on
  12h_4g and 6 on 24h_4g (caps 3); moved while pending with scontrol update (12h_4g 3 · 24h_1g 4 · 24h_4g 3 · 4d_1g 4); script fixed.
  evaluate.py now counts an unfenced CUDA OOM row as too_long (the 45-frame clip9_d2 prompts are the longest unfenced prompts yet).
- Collection script `experiments/unit_table.py` (CPU): newest run per cell -> the plan's per-task table (T, E per unit, P* with its unit,
  O(N) / F(N) from the existing oracle-gate and official rows on the SAME qids, wall = P* - T with a paired bootstrap CI, resolution /
  temporal gains, fence cost, retrieval room, D(U*) AUC vs hard / easy, recall@spec99) + E by k and the unit fallbacks -> `s1u_unit/TABLE.md`
  (+ .csv). Checked on a synthetic run tree and on the real partial state (O / F columns only, until the cells land). Gotcha: run_logged
  drops `runner-*.log` into the cell dir, so a newest-run glob must require eval.csv / metrics.csv.
- **First cells back (2026-10-06 16:20).** HERBench **T (170568, 582 rows) = 226/582 = 0.388 [0.349, 0.428]**, per task: AC 0.040 · AGAR 0.719 ·
  AGBI 0.840 · AGLT 0.820 · ASII 0.680 · FAM 0.440 · FOM 0.300 · MEGL 0.160 · MPDR 0.280 · RLPC 0.060 · SVA 0.300 · TSO 0.140 (chance 0.2).
  Inside the pre-registered bands except FAM (0.44 from text alone, band <= 0.2) and SVA at 0.30. Run dir
  `s1u_unit/T/uniform_N8/20261006_161034_faithful_T`. Command lines of 170569 / 170572-74 / 170576 verified (PASS).
- INCIDENT (mine): the wrapper's generation budget defaulted to 8 tokens for every dataset; MMReD answers are JSON (~10 tokens), so the MMReD
  smoke's T had parse_fail 24/24 and E 9/22 (170567; D unaffected: no generation). Cancelled 170576 / 170577 / 170579 / 170580 (MMReD T / E),
  wrapper now defaults MAX_NEW to 24 on MMReD (8 on the MCQ datasets), resubmitted as 170607 / 170608 (T seq 8 / 16) and 170609 / 170610
  (E seq 8 / 16). The MMReD smoke's D row (192 units, AUC 0.662, yes-rate on evidence frames 0.18) stands as a pipeline check only.
- Throughput: E frame@lo 532 rows in ~4 min; D frame@lo ~4.6 units/s (yes on 11/200 evidence units at lo in the first 50 rows).
- **Smoke 170612 PASS (30 min on an A100 40 GB, off n315):** T, E frame@hi (tokens_mean 3,251 -> the hi mode is applied), E clip9_d2@hi
  (tokens_mean 24,096, max row 45 frames, too_long 0, parse_fail 0), D frame + clip9_d2 @hi (82 units each, finite). The 09-30 smoke on n315
  (170566) had sat > 15 min in model load on the saturated H200 node and was cancelled.
- **E frame@lo (170569, 532 rows) = 332/532 = 0.624 [0.583, 0.665]**, tokens_mean 710, no fallbacks; per task AC 0.740 · AGAR 0.781 ·
  FAM 0.720 · FOM 0.640 · SVA 0.300 · TSO 0.720 (others in the run dir); by k: k = 1 0.851 (n 174), k = 2-4 0.478 (n 301). AC k = 1 rows
  0.895 (38) vs k >= 2 rows 0.25: the frozen model counts one handed-over frame and little more (the aggregation wall, not perception).
  Run dir `s1u_unit/E_frame_lo/20261006_162701_faithful_E-frame_reslo`.
- **D frame@lo (170572, 4,277 units, 34 min):** the model's own yes/no on ONE low-resolution frame. AUC vs hard / easy negatives:
  SVA 0.888 / 0.920 · TSO 0.858 / 0.897 · AGLT 0.754 / 0.717 · AGBI 0.748 / 0.668 · AGAR 0.653 / 0.623 · MPDR 0.640 / 0.606 · AC 0.617 / 0.808 ·
  MEGL 0.616 / 0.593 · ASII 0.599 / 0.741 · FAM 0.596 / 0.727 · FOM 0.577 / 0.640 · all 0.685 / 0.735. Yes-rate on true evidence units is low
  everywhere (AC 0.03, FAM 0.07, FOM 0.10, MPDR 0.00, SVA 0.34): the judge answers "no" to almost every single frame; the ranking carries
  the signal. Precision@spec95 is 0.44-0.93 here because pos:neg is ~1:1 by construction (not the 1-4 % of uniform sampling).
  Run dir `s1u_unit/D_frame_lo/20261006_*_D-frame_reslo`.
- **MMReD T (170607 / 170608, 1,200 rows each, parse_fail 0 at 24 tokens): seq_len_8 0.189 [0.167, 0.211], seq_len_16 0.154 [0.134, 0.175]**
  (steps_in_room 0.36 / 0.18, n_empty 0.26 / 0.12, crowd_count 0.18 / 0.18, positional and where_spend 0.00). The MMReD text floor.

## [2026-10-07] UNIT baseline wave 1 COMPLETE (Qwen2.5-VL-7B x HERBench 582 pinned rows + MMReD anchor): perception is NOT the wall on the action / ordering tasks; the FENCE is
Tables: `outputs/scaleup/herbench/qwen2.5-vl-7b/s1u_unit/TABLE.md` (oracle column = uniform cells), `TABLE_planted_oracle.md` /
`TABLE_isolated_oracle.md` (oracle column = the 09-28/29 exact-evidence cells at 512 px: the matched "fence cost"), MMReD
`outputs/scaleup/mmred/qwen2.5-vl-7b/s1u_unit/TABLE_seq{8,16}.md`; all from `experiments/unit_table.py`. 13 wave jobs + 1 smoke, 0 failures,
~16 GPU-h. Every E cell: parse_fail 0, too_long 0 (clip9_d2 @hi = 25.6 K tokens mean, 45 frames max, on 40 GB A100s / the H200).

**HERBench, 532 rows with evidence units (T on all 582). E at hi (1 MP) unless noted; P* = smallest unit within 1 point of the best E@hi:**
| task | T | E frame lo | E frame hi | clip3_d1 | clip5_d1 | clip5_d2 | clip9_d2 | P* (U*) | wall P*-T [paired CI] |
| AC | 0.04 | 0.74 | 0.68 | 0.46 | 0.30 | 0.36 | 0.30 | 0.68 frame | 0.64 [0.50, 0.78] |
| TSO | 0.14 | 0.72 | 0.74 | 0.72 | 0.56 | 0.70 | 0.54 | 0.74 frame | 0.60 [0.46, 0.74] |
| FOM | 0.30 | 0.64 | 0.74 | 0.76 | 0.80 | 0.80 | 0.84 | 0.84 clip9_d2 | 0.54 [0.40, 0.68] |
| FAM | 0.44 | 0.72 | 0.78 | 0.82 | 0.78 | 0.82 | 0.80 | 0.82 clip3_d1 | 0.38 [0.22, 0.54] |
| ASII | 0.68 | 0.80 | 0.84 | 0.82 | 0.84 | 0.86 | 0.84 | 0.86 clip5_d2 | 0.18 [0.08, 0.30] |
| AGBI | 0.84 | 0.92 | 0.96 | 0.92 | 0.92 | 0.90 | 0.92 | 0.96 frame | 0.12 [0.04, 0.22] |
| AGAR | 0.72 | 0.78 | 0.72 | 0.84 | 0.84 | 0.84 | 0.81 | 0.84 clip3_d1 | 0.125 [-0.03, 0.28] |
| MEGL | 0.16 | 0.22 | 0.18 | 0.22 | 0.20 | 0.24 | 0.18 | 0.24 | 0.08 [-0.04, 0.22] |
| SVA | 0.30 | 0.30 | 0.30 | 0.30 | 0.32 | 0.32 | 0.36 | 0.36 | 0.06 [-0.12, 0.24] |
| AGLT | 0.82 | 0.84 | 0.82 | 0.78 | 0.72 | 0.78 | 0.78 | 0.82 frame | 0.00 [-0.10, 0.12] |
| MPDR | 0.28 | 0.24 | 0.24 | 0.26 | 0.20 | 0.28 | 0.24 | 0.28 | 0.00 [-0.14, 0.14] |
| ALL (532) | 0.419 | 0.624 | 0.633 | 0.620 | 0.581 | 0.620 | 0.594 | 0.633 frame | 0.214 [0.169, 0.263] |
By k (pooled, frame@hi): k = 1 rows 0.828 (n 174), k = 2-4 0.502 (n 301); AC k = 1 rows ~0.9, AC k >= 2 rows ~0.25 at every unit.
- **Perception walls (rule 1: P* - T not above the CI): SVA, MEGL, MPDR, AGLT, AGAR.** AGAR / AGLT (and AGBI at T 0.84) are text-answerable;
  SVA ("distorted" shots), MEGL, MPDR do not move even with the exact annotated units handed over -> no method cell on them with this backbone.
- **Method targets: TSO, FOM, FAM, AC (k >= 2 is the counting wall), ASII.**
- **Resolution is not the wall:** frame hi - lo = -0.06 (AC) ... +0.10 (FOM), pooled +0.009. (Band "<= 0.05": met except FOM 0.10.)
- **The unit is task-dependent:** clips add +0.10 FOM, +0.125 AGAR, +0.04 FAM, +0.02 ASII, but HURT the two tasks whose answer is read off the
  number / order of units: AC 0.68 -> 0.30-0.46 and TSO 0.74 -> 0.54-0.72 (pooled: no gain). U* per task = frame (AC, TSO, AGBI, AGLT),
  clip3_d1 (FAM, AGAR), clip5_d2 (ASII), clip9_d2 (FOM). (Band "clips +0.03-0.10 on HD-EPIC actions": met for FOM / FAM; "~0 on trailers": wrong, negative.)
- **FENCE COST is the big number.** The oracle-gated FENCED read of the same units (09-28 planted cells, 512 px, block-0 positions, no
  cross-block attention; common rows 450, AC only 18 at N = 8) vs E frame@lo (the matched resolution): TSO 0.30 vs 0.72 · FAM 0.46 vs 0.72 ·
  FOM 0.42 vs 0.64 · AC 0.44 / 0.52 (N 8 / 16) vs 0.74 · ASII 0.68 (N 16) vs 0.80 · AGLT 0.84 = 0.84 · AGBI 0.90 vs 0.92 · AGAR 0.81 vs 0.78 ·
  MEGL 0.16 vs 0.22 · MPDR 0.28 vs 0.24 · SVA 0.24 vs 0.30; pooled 0.476 / 0.495 vs 0.624. Isolated-protocol cells: same picture (pooled 0.516 / 0.529;
  AGLT 0.75, MEGL 0.08-0.18, MPDR 0.19). Ordering (TSO), "which did NOT happen" (FAM / FOM) and counting (AC) are exactly the operations
  that need the kept units read JOINTLY and in order; the fence as built (isolated blocks, reset positions, read = prefix + kept blocks)
  loses 0.26-0.42 on them. Caveat: 512 px vs 1 MP and the 09-28 protocol; a matched fenced-on-U* cell (hi, same units) is the follow-up.
- **Retrieval room (P* - official uniform row at 1 MP, N 8 / 16):** TSO +0.58 / +0.46 · FAM +0.28 / +0.26 · FOM +0.28 / +0.28 · ASII +0.10 ·
  AGBI +0.06 · AC -0.06 / +0.08 (the official N = 8 row is the "answer 1" prior: 38 of 50 golds are 1) · SVA -0.14 / -0.08 (more frames than
  the annotated evidence HELP: the annotation is not the sufficient evidence for SVA).
- **D, the model's own yes/no on one unit (pos vs hard negatives, AUC; easy in parentheses):** frame@hi AC 0.67 (0.87) · FAM 0.63 (0.79) ·
  FOM 0.61 (0.71) · ASII 0.60 (0.79) · TSO 0.87 (0.91) · SVA 0.90 (0.92) · AGBI 0.79 · MPDR 0.68 · all 0.711 (0.784). Clips help detection on the
  HD-EPIC actions: AC 0.76 (0.90) at clip3_d1, FAM 0.67 (0.85), FOM 0.67 (0.80), ASII 0.63 (0.83) — and hurt the trailers (TSO 0.64 at clip3,
  shot-boundary frames). lo -> hi: AC 0.62 -> 0.67, all 0.685 -> 0.711. Recall at 99 % specificity <= 0.34 everywhere; yes-rate on true
  evidence units 0.04-0.36: the model's own vote cannot gate at N = 256 (1-4 % positives); a TRAINED gate stays necessary (rule 3).
  (Band "D(frame hi) AUROC ~0.8 on AC": met vs easy 0.87, not vs hard 0.67; "clips ~0.9": vs easy 0.90, hard 0.76.)
- Pre-registered T bands: met except FAM (0.44 from text; band <= 0.2) and SVA 0.30; E(frame hi) FAM / FOM 0.78 / 0.74 exceed the 0.5-0.7 band;
  SVA E 0.30 refutes "distinct shots >= 0.7": SVA is not a shot-recognition task for this model.

**MMReD anchor (Qwen, 50 rows / qtype, one 512 px frame = one unit):** T 0.189 (seq 8) / 0.154 (seq 16) -> E(evidence frames only) **0.640**
(n 1,142; k = 1 0.831, k = 2-4 0.742) / **0.605** (n 1,172) vs the official rows 0.515 / 0.415: retrieval room +0.125 / +0.19 at N <= 16.
Per qtype (seq 8): positional needles 1.00 (char_at_frame, first_app), room_on_char_first_app 0.86, last_at_room 0.675, n_empty 0.56,
who_spend 0.48, where_spend 0.36, steps_in_room 0.32, rooms_visited 0.30, **crowd_count 0.00** (k evidence frames shown, the answer is k:
the model never counts them). D(frame) per-frame judge: char_at_frame / first_at_room / n_empty / steps_in_room AUC 1.00, who_spend 0.99,
crowd_count 0.84 (pooled 0.71 only because calibration differs by qtype). **The anchor contrast: on MMReD the per-frame fact is read
perfectly and the wall is aggregation (counting); on HERBench actions the unit is read at 0.7-0.85 but detected weakly (hard AUC 0.6-0.75),
and the fence costs 0.26-0.42 on top.**

**What this changes for SCALEUP:** (1) method cells on HERBench = TSO, FOM, FAM, AC, ASII with per-task units; SVA / MEGL / MPDR excluded as
perception walls, AGAR / AGLT / AGBI as text-answerable; (2) the read must see the kept units jointly and in order (a second unfenced pass
over the kept units, or kept positions) — the deferred "fenced on U*" cell is now the first method cell, with the 0.26-0.42 fence cost as its
target; (3) resolution stays at 1 MP; (4) the gate must be trained (the model's own vote is too weak at long N); (5) W2 MINERVA and W3
InternVL / Gemma run the same T / E(frame, clip3_d1, clip9_d2 @hi) / D(frame, clip3_d1 @hi) subset. RESULTS.md untouched (no "log this").
- **W2 prep DONE (170855, 3 min):** MINERVA `units_native/` for the pinned 489 rows (`sbatch/lib/splits/qids_minerva_50.txt`: up to 50 per skill with
  regex-parsed evidence and a decodable pool; counterfactual 31, situational 30, state_changes 15, goal 14): 1,443 positive units, 1,236 hard +
  1,440 easy negatives, 3.02 GB (640x360 / 854x480 mirror videos), verify clean.
- **W3 smokes (1 row per task, HERBench units, frame + clip3_d1 @hi):** InternVL3.5-8B (170856, 13 min) runs end to end; its hi mode = dynamic
  tiling IS active (E frame tokens_mean 7,194 ~ 10 tiles x 256 per frame; clip3 19.5 K). Gemma-3-12B (170857, 12 min) runs end to end but its
  hi mode did NOT activate: E frame tokens_mean 909 = one 256-token tile per frame on 16:9 frames (pan-and-scan should crop at ratio >= 1.2).
  Diagnosing the processor path before any Gemma hi cell; Gemma at its default (one tile) is still a valid "lo" row.
- **INCIDENT + FIX (resolution modes on the tile / crop backbones):** `set_resolution` set the image-processor attributes, but the
  processor's chat-template path merges its CLASS-LEVEL defaults over them (Gemma3 `do_pan_and_scan=False`, InternVL `crop_to_patches=True`):
  Gemma's hi mode stayed one tile (smoke 170857) and InternVL's lo mode would have tiled. Fix: `set_resolution` stores the mode's kwargs on the
  processor and `bb.encode` forwards them with every `apply_chat_template` call; `tests/test_backbones.py::test_resolution_modes` now pins the
  image-token counts on a 1920x1080 frame through encode: Qwen 180 / 1,222, InternVL 256 / 2,304, Gemma 256 / 768 (lo / hi). Qwen rows are
  unaffected (max_pixels was always applied). The InternVL lo cells 170865 / 170867 were cancelled before start and resubmitted (170871 / 170872).
  Note for the record: InternVL's default through the chat template IS dynamic tiling (9 tiles on 16:9, 1 tile on the square 512 px MMReD
  renders), so the earlier InternVL MMReD rows are unaffected.
- **W2 + W3 submitted 2026-10-07 (reduced unit set: E frame@lo + {frame, clip3_d1, clip9_d2}@hi — InternVL without clip9_d2, 12 tiles x 45 frames
  does not fit —, D frame@lo + {frame, clip3_d1}@hi; MMReD anchors chained T + E + D per split):** MINERVA x Qwen 170859-170863; HERBench x
  InternVL3.5-8B 170864, 170866, 170868, 170871 (E lo), 170872 (D lo); MMReD x InternVL 170869 / 170870; HERBench x Gemma-3-12B 170873-170877;
  MMReD x Gemma 170878 / 170879. Collect: `experiments/unit_table.py --dataset minerva` and `--backbone internvl3.5-8b | gemma-3-12b`.

## [2026-10-07 09:30] UNIT baseline W2 + W3 COMPLETE (19 jobs, 0 failures, ~14 GPU-h): the W1 picture holds on MINERVA and on two more backbones
Tables: `outputs/scaleup/minerva/qwen2.5-vl-7b/s1u_unit/TABLE.md` (official column = the uniform N=32 reference row on the same rows),
`outputs/scaleup/herbench/{internvl3.5-8b,gemma-3-12b}/s1u_unit/TABLE.md`, `outputs/scaleup/mmred/{internvl3.5-8b,gemma-3-12b}/s1u_unit/TABLE_seq{8,16}.md`.
Reduced unit set (E frame@lo + frame / clip3_d1 / clip9_d2 @hi; InternVL without clip9_d2; D frame@lo + frame / clip3_d1 @hi).

**MINERVA x Qwen (489 pinned rows, regex evidence = lower bound; T on the same rows):** T 0.186 -> E frame lo 0.354 / hi 0.362 / clip3 0.405 /
**clip9 0.421** (official uniform N=32 row on these rows 0.284). Clips HELP here (+0.06 pooled): event_occurrence 0.30 -> 0.52, spatial 0.28 -> 0.42,
temporal 0.28 -> 0.42, object_recognition 0.46 -> 0.52, cause_and_effect 0.35 -> 0.47; reading 0.62 at the frame; counting 0.32 at the frame (clips
0.22-0.26). Walls (P* - T, CI through 0): counterfactual 0.03, numerical 0.06, counting 0.12, goal 0.14; targets: reading 0.44, event_occurrence
0.40, situational 0.37, object_recognition 0.36, state_changes 0.33, spatial 0.30, temporal 0.24, cause_and_effect 0.22. D (own yes/no, hard
negatives) is near chance on MINERVA: pooled 0.56 (frame) -> 0.61 (clip3); reading 0.67; yes-rate on evidence units 0.04-0.26 — the regex
timestamps make hard negatives 2 s from a possibly-approximate time, and the model's own detection cannot be trusted here at all.

**HERBench x InternVL3.5-8B (non-thinking; 532 rows):** T **0.513** (AC 0.58, AGLT 0.90, AGBI 0.94, ASII 0.74 from text) -> E frame lo 0.643 =
hi 0.643, clip3 0.622; pooled wall 0.130 [0.086, 0.173]. Walls: AGLT -0.04, MPDR 0.00, MEGL -0.02, ASII 0.02 (clip3 0.50!), AGBI 0.04, AGAR 0.09;
targets: TSO 0.46 (E 0.78), FOM 0.42 (clip3 0.74), FAM 0.28 (clip3 0.74), SVA 0.20 (T 0.14 -> E 0.34), AC 0.18 (E 0.76-0.80, k = 1 prior).
Resolution gain 0.00 pooled (tiling vs one tile). D: clips lift detection on EVERY task here: hard AUC frame hi -> clip3: TSO 0.82 -> **0.95**,
SVA 0.77 -> 0.92, AC 0.65 -> 0.69, FAM 0.59 -> 0.69, FOM 0.59 -> 0.68, ASII 0.58 -> 0.63; pooled 0.60 -> 0.67.

**HERBench x Gemma-3-12B (532 rows):** T 0.335 -> E frame lo 0.479 / hi 0.496 / clip3 0.492 / clip9 0.496; pooled wall 0.162 [0.116, 0.209]. The
weakest reader of the three (E 0.50 vs 0.63 / 0.64): TSO only 0.28-0.32 with the shots handed over (T 0.04), FAM 0.56, FOM 0.58, AC 0.76 (k = 1 prior),
AGAR 0.91 at clip9, AGLT 0.64 (T 0.48: less text-answerable than Qwen / InternVL). Walls: AGBI 0.06, MEGL 0.08, MPDR -0.02; targets AC 0.50, FOM 0.30,
AGAR 0.28, FAM 0.26, SVA 0.24, TSO 0.24, ASII 0.20, AGLT 0.16. Resolution (pan-and-scan) +0.017 pooled. D: pooled hard 0.58 (frame hi) -> 0.62
(clip3); SVA 0.81, TSO 0.69, AC 0.62-0.65, FAM 0.53-0.60, FOM 0.49-0.56 (chance).

**MMReD anchors on the new backbones (50 rows / qtype):** InternVL T 0.198 / 0.200 -> E(evidence frames) **0.671 / 0.602** (official 0.561 / 0.478);
Gemma T 0.142 / 0.144 -> E **0.599 / 0.575** (official 0.472 / 0.388). crowd_count 0.00 on both at both lengths, steps_in_room 0.42 / 0.32 (IV),
0.21 / 0.19 (Gemma), char_at_frame 0.98 / 0.94 (IV), 1.00 / 0.96 (Gemma). D per-frame judge: steps_in_room AUC 1.00 on both, char_at_frame 0.82-0.93
(IV) / 1.00 (Gemma), crowd_count 0.78-0.84. The anchor contrast holds on all three backbones: per-frame fact readable, counting is the wall.

**Cross-backbone, HERBench (pooled T -> E frame@hi; wall):** Qwen 0.419 -> 0.633 (0.214) · InternVL 0.513 -> 0.643 (0.130) · Gemma 0.335 -> 0.496 (0.162).
Shared walls: MEGL, MPDR (every backbone), AGBI / AGLT (text-answerable on Qwen and InternVL); shared targets: FOM, FAM, AC (k = 1), TSO (Qwen,
InternVL; Gemma cannot order shots at all). SVA is a wall on Qwen only (its T is 0.30; InternVL / Gemma start at 0.06-0.14 and reach 0.30-0.34).
Clips: task-dependent on Qwen (hurt AC / TSO), neutral-to-negative on InternVL's E (ASII collapses to 0.50 at clip3) but strongly positive for
InternVL's detection, positive on MINERVA. The per-task unit U* therefore has to be chosen per (task, backbone) — the plan's rule 2 as written.
Resolution: 0.00 / +0.017 / +0.009 pooled on the three backbones — settled: it is not the wall anywhere.
- Results page (tables, minimal text; W1-W3 incl. fence cost and the per-task verdict matrix): https://claude.ai/artifact/XuHyW2HzEW4niNKXLsVCQk (Tal asked 2026-10-07; private until shared).

## [2026-10-10 21:30] VNBench adopted as a main benchmark: data landed, adapter + prep written, UNIT baseline wave to run overnight (Tal: "research autonomously, clean minimal code, report back")
Plan `docs/VNBENCH_2026-10-09.md` (= `~/.claude/plans/i-think-i-want-abstract-sparrow.md`, approved 2026-10-09). Decisions: all 9 subtasks; try-0 rows
only for the baseline (the official all-four-tries circular score = a later comparability cell); Claude writes every piece.
**Dataset facts verified first-hand** (json in the HF cache + the July 448 px frames of `data/vnbench_cnt`): 5,400 rows = 1,350 videos x 4 option
orders; 9 subtasks x 150 videos; `needle_time` = integer start seconds in the mp4's FINAL timeline; a needle is on screen EXACTLY 1 s from its start
(subtitle visible at t+0.23..t+0.77, absent at t-0.03 and t+1.04 — the July prep's 1.5 s window over-labelled); insert needles lengthen the mp4 by 1 s
each, so the json `length` (the haystack's) is shorter than an insert video; the json `type` has ret_insert1/2 swapped relative to the filenames (the
upstream scorer swaps them back at report time) -> qtype = filename suffix (ret_insert1 = fruit, ret_insert2 = landmark), raw type in meta; official
prompt = the MINERVA template with 4 options (byte-equal, pinned); official letter rule = cut at the first '.', then 'A' in pred / elif 'B' ... (fixed order).
For a 1 s range the stored unit grid keeps offsets -1/0/+1 only: the five unit names collapse to `frame` (midpoint t+0.5) and the 3-frame `clip5_d1`.
**Built (uncommitted on theory-2; 15/15 CPU test files green):** `core/data/videoqa.py` (VNBENCH_TASKS, NEEDLE_DUR, parse_vnbench_evidence ->
ranges [t, t+1], `VideoMCQ.group_of` hook, `VNBench` with group = haystack), `core/data/mcq.py` (vnbench_prompt / vnbench_extract), the registry,
`experiments/prepare_video.py` (rows_vnbench with meta.tries / gt_rule / raw_type; stage_videos_vnbench = unzip + decoded-duration probe asserting every
needle fits; `--tries`), `sbatch/{unit_baseline,prepare_video}.sbatch`, `sbatch/unit_submit.sh`, `sbatch/lib/splits/qids_vnbench_try0.txt`, `data/README.md`.
**Data:** `data/vnbench -> /rg/shocher_prj/lab_data/vnbench/official`: json + the 10.9 GB Drive zip (gdown, 1,350 mp4, 11.0 GB) in `hf/`; rows 1,350 /
150 per qtype, answers A 340 / B 328 / C 349 / D 333; k mean 3.6 (cnt_edit1 / cnt_insert1), 4 (ord*, cnt_edit2), 1 (ret*). Prep job **175136**
(4h_0g: videos -> probe -> pool_native -> verify -> units -> verify_units).
**Pre-registered bands (plan §7):** T ≈ 0.25 everywhere (no text prior; counting options maybe slightly above) -> nothing text-answerable. E(frame@hi):
ret_edit1 ≥ 0.9, ret_insert1 (fruit) ≥ 0.8, ret_insert2 (landmark) 0.6–0.8, ord* ≥ 0.8 (needles shown in order), cnt k = 1 ≈ 1.0 falling past k = 2–3,
cnt_edit2 0.3–0.5. Resolution ≈ 0 except possibly ret_edit1 at lo. Clips ≈ 0 (static needles). D(frame) AUROC ≈ 1.0 vs hard and easy. If the bands
hold, VNBench = "perception perfect, aggregation wall" on real footage; the wall is in k, not N. Try-0 accuracy is an upper bound of the official score.

## [2026-10-11 01:40] VNBench night run COMPLETE (Qwen2.5-VL-7B 4-bit, 1,350 try-0 rows): perception is perfect, the frozen read aggregates only with frames-first + full attention, and aggregation collapses with N even when every needle is in view
Autonomous overnight run (Tal: "research autonomously, clean minimal code, report in the morning"). Plan `docs/VNBENCH_2026-10-09.md`.
Tables: `outputs/scaleup/vnbench/qwen2.5-vl-7b/s1u_unit/TABLE.md` (UNIT seven columns + gaps + by-k), `…/CURVES.md` (accuracy vs N per
subtask / per true k / exact needle-in-view split, every arm; `experiments/curve_table.py`), figure `…/fig/F_vnbench_collapse.{png,pdf,csv}`
(`experiments/figs/vnbench_fig.py`). Ledger `outputs/scaleup/jobs.tsv` (175136-175250); ~14 GPU-h; 0 failures except prep 175136
(the `verify` stage looped over the `evidence` protocol — pre-existing bug since 10-06, fixed, frames were already complete).
**Data (verified):** 1,350 mp4 (320x240: 513, 640x480: 315, 640x360: 180, 1280x720: 72; 10.0–175.6 s), decoded durations confirm `needle_time`
in the mp4's own timeline (121 rows end past the json `length`, 0 past the decoded duration); pool_native 27 GB; units_native 5.5 GB,
3 frames per positive unit (t, t+0.5, t+1: the subtitle is visible at t and t+0.5 and GONE at t+1.0, eyeballed). Negatives dropped on the
dense short videos (cnt/ord hard present 336–371 of 541–600; ret 145–147 of 150). `uniform` all N; `planted` N=8 1,246 (k>N/2) … N=128 1,198
(too few fillers); N=256 impossible (pool = 256).
**UNIT baseline (regimes T / E / D; TABLE.md):** T **0.250** [0.229, 0.273] = chance on every subtask (0.18–0.33) → nothing text-answerable.
E frame lo / hi **0.880 / 0.878** (tokens 515 / 1,082): ret_edit1 1.00, ret_insert1 0.99–1.00, ret_insert2 0.95; ord 0.99 / 0.99 / 0.99;
cnt_edit1 **1.00 (k up to 6)**, cnt_insert1 0.81, cnt_edit2 0.18–0.21 = the only perception wall (count objects inside 4 images, sum 4–16);
by k 0.97 / 0.83 / 0.81. Resolution gain −0.002 (settled, as on the other datasets). E clip5_d1@hi 0.807: the 3-frame unit HURTS counting
(cnt_edit1 0.99→0.79, cnt_insert1 0.81→0.48, k≥5 0.78→0.38) — duplicate views inflate the count (HERBench AC/TSO again). D frame (9,034 units)
per-task AUROC vs hard: ret 1.00 / 1.00 / 0.95, cnt 0.99 / 0.99 / 0.99, ord 0.99 / 0.98 / 0.92; hard = easy (synthetic needles); pooled 0.94,
rec@spec99 0.49 — the model's raw "yes" is rare on order/count questions (yes-rate 0.00–0.24 vs 0.99 on ret), so one global threshold is weak
while the within-task ranking is near-perfect. Derived: wall P*−T 0.57–0.81 everywhere but cnt_edit2 (−0.12); fence cost (E frame hi − planted
oracle gate N=8) ret 0.00–0.03, ord 0.71–0.79, cnt 0.44–0.77; retrieval room vs uniform N=8 0.48 pooled.
**Collapse ladders (lo res, all rows; CURVES.md, figure):**
- `planted` plain (every needle in view): ALL **0.84 / 0.79 / 0.76 / 0.72 / 0.69** at N=8/16/32/64/128. ret flat (1.00 / 1.00 / 0.94→0.85);
  ord 0.97→0.83, 0.93→0.68, 0.86→0.48; cnt_edit1 0.80→0.58, cnt_insert1 0.78→0.39; cnt_edit2 0.23 flat. By k: k=1 0.98→0.93, k=2 0.96→0.73,
  k=3–4 0.73→0.53, k=5–6 0.46 (N=16)→0.27. = the share-law collapse on real footage: error grows with N at fixed k, faster for larger k.
- `uniform` plain (official sampling): ALL **0.40 / 0.49 / 0.58 / 0.67 / 0.68 / 0.65** (N=8…256; 175153 / 175154 / 175240): rises because needles come into view
  (exact in-view split: none 0.25 = chance; every needle 0.93 (236 rows @N=8) → 0.69 (1,301 @N=128) → 0.65 (all 1,350 @N=256)); ordering peaks at N=64 and falls at
  128 (ord_insert2 0.59→0.43); k=5–6 ≤ 0.28 at every N. The report's "coverage" column uses the ±δ label rule and over-counts; use the exact split.
- fenced + oracle gate (`planted`, batched path): **0.53 / 0.49 / 0.49 / 0.49 / 0.53** — flat by construction (the same k blocks at every N) and
  low: ret 1.00 / 0.99 / 0.93, ord = chance (0.20–0.30), cnt 0.18–0.37; by k 0.94 / 0.43 / 0.25 / 0.00.
**Fence-cost decomposition (`planted`, pooled; N=8 / 16 / 32 / 64):** plain (frames first, no fence) 0.837 / 0.795 / 0.755 / 0.717 ·
question-first unfenced 0.589 / 0.482 / 0.374 / 0.359 · fence only (question LAST, all blocks kept, dense masked) 0.499 / 0.459 / 0.436 / 0.372 ·
fenced question-first all kept 0.465 / 0.323 / 0.250 / 0.205 · + oracle gate 0.529 / 0.489 / 0.489 / 0.491. Per task at N=8 (ret | ord | cnt):
plain 1.00/1.00/0.94 | 0.97/0.93/0.86 | 0.80/0.23/0.78; qfirst 0.99/0.99/0.71 | 0.59/0.38/0.39 | 0.33/0.30/0.51; fence-only 1.00/0.99/0.75 |
0.25/0.23/0.23 | 0.35/0.21/0.40; gated 1.00/0.99/0.93 | 0.29/0.20/0.28 | 0.23/0.32/0.37. → the per-block position reset ERASES block order and
count on its own (ordering at chance with the question last); the question-first layout is a second, independent loss that grows with N; the
gate restores retrieval and holds the fenced read flat where the ungated fence collapses (0.47→0.32→0.25). A FROZEN reader cannot aggregate kept
blocks under either; the method's READ step must be trained (on MMReD the LoRA readers do this; VNBench has no train split).
**Pre-registered bands (STATE 2026-10-10):** T ≈ 0.25 ✓; E ret_edit1 ≥ 0.9 ✓ (1.00), fruit ≥ 0.8 ✓ (1.00), landmark 0.6–0.8 ✗ higher (0.95);
ord ≥ 0.8 ✓ (0.99); cnt k=1 ≈ 1.0 ✓ but "falling past k=2–3" ✗ — handed the needle frames, counting subtitles is perfect to k=6 (the MMReD
"never above 2" wall is a haystack effect, not a count-of-frames limit); cnt_edit2 0.3–0.5 ✗ lower (0.2 = wall); resolution ≈ 0 ✓; clips ≈ 0 ✗
(negative on counting); D ≈ 1.0 ✓ per task. Verdict as pre-registered: VNBench = "perception perfect, aggregation wall" on real footage, and the
wall is in k AND in N once the needles are in view.
**All cells landed** (last two: uniform N=256 175240, 5.4 h; fenced question-first N=64 175482, 4.1 h — addenda below).
**Not run / proposed:** the official all-four-tries circular score (rows carry `meta.tries`; `--tries 0 1 2 3` re-prep + uniform N=16/64; 4x
cost; published Qwen2-VL-7B 1 fps 224 px: ret 69.1 / ord 12.4 / cnt 20.0 vs our try-0 N=64: ret 0.89 / ord 0.73 / cnt 0.39 on Qwen2.5-VL);
D on the clip unit; gate_capture per-block probe (needs the fence; the D regime already gives per-task AUC ≥ 0.92 from the model's own vote).
**Slope of error vs log2 N (least squares over N=8…128; CPU, from the eval.csv files):** `planted` plain: k=1 +0.012 / doubling, k=2 +0.061,
k=3–4 +0.050, k=5–6 +0.063; retrieval +0.008, ordering +0.064, counting (edit1, insert1) +0.078. `uniform` plain restricted to the rows with
EVERY needle in view (exact grid check): k=1 +0.010, k=2 +0.084, k=3–4 +0.042, k=5–6 +0.051; retrieval +0.008, ordering +0.055, counting +0.094.
The two protocols agree: once the needles are visible, aggregation error grows ≈ linearly in log N (0.05–0.09 per doubling) while retrieval is
flat (0.01) — the haystack hurts the joint read, not the find.

**Addendum 04:30 — decomposition arms at N=32/64 landed** (175236 ✓, 175250 ✓; 175237 TIMEOUT at N=64 after 600/1,344 rows — rows are
interleaved across subtasks, running acc 0.18; rerun as 175482). Pooled N=8/16/32/64: question-first unfenced 0.589 / 0.482 / 0.374 / 0.359;
fence only (question last, all kept) 0.499 / 0.459 / 0.436 / 0.372; fenced question-first all kept 0.465 / 0.323 / 0.250 / 0.205 (175482). The new fact:
WITHOUT a gate the fence makes even retrieval N-sensitive. k=1 rows: plain 0.98→0.93 (N=8→128); fence-only 0.91 / 0.88 / 0.81 / 0.67; fenced
q-first 0.81 / 0.53 / 0.39 / 0.31; q-first unfenced 0.87 / 0.75 / 0.56 / 0.52. Per task under fence-only: ret_edit1 1.00 at every N,
ret_insert1 0.99→0.76, ret_insert2 0.75→0.25 (the landmark needle, the hardest to read, goes first). Ordering stays at chance (0.18–0.30) and
counting ≤ 0.35 under every fenced arm at every N; k=5–6 0.00–0.02. The oracle gate (same fence, same layout, only the k needle blocks kept)
holds retrieval at 1.00 / 0.99 / 0.93 at every N (ret_insert2 0.93 vs 0.25–0.34 ungated at N=32–64): the ungated fenced collapse is a share
effect of the N−k distractor blocks, which is exactly what the gate removes. So on VNBench the gate's entire contribution is retrieval under
dilution; it adds nothing to ordering or counting because the per-block reset has already erased them. Error per doubling of N on k=1 rows:
plain +0.01, fence-only +0.11 (N=16→64), q-first +0.12 (16→64), fenced q-first +0.17 (8→64).

**Addendum 09:30 — the last two cells.** `uniform` plain N=256 (175240, 5.4 h): **0.646** [0.621, 0.671]; per task ret 1.00 / 0.99 / 0.87,
ord 0.80 / 0.51 / 0.43, cnt 0.60 / 0.30 / 0.32; by k 0.94 / 0.71 / 0.50 / 0.24. At N=256 the official grid samples every needle of every row
(exact check: 1,350 / 1,350), so the official-sampling curve becomes a pure read curve — and it TURNS DOWN: 0.68 (N=128) → 0.65; ordering
0.89→0.80 and 0.69→0.51, cnt_edit1 0.63→0.60, retrieval flat. The every-needle-in-view rows now run 0.93 / 0.83 / 0.79 / 0.75 / 0.69 / 0.65
(N=8→256), the same slope as the planted ladder (0.84→0.69 at N=128): the frozen read's collapse in N is reproduced under the benchmark's own
sampling, with no planting. Family means at N=256 (try-0, single try): ret 0.95 / ord 0.58 / cnt 0.41 — an upper bound of the circular 4-try
score (R2); the published Qwen2-VL-7B row (1 fps, 224 px) is 69.1 / 12.4 / 20.0. Fenced question-first all kept N=64 (175482): **0.205**
[0.184, 0.227]; ordering 0.11–0.16 (below chance = the letter prior), retrieval 0.39 / 0.17 / 0.27, k=1 0.31. Ladder complete:
0.465 / 0.323 / 0.250 / 0.205 vs the oracle-gated 0.529 / 0.489 / 0.489 / 0.491 on the same fence and layout.

## [2026-10-11 15:45] VNBench week 1 COMPLETE except two Gemma N=64 cells (cells 1-6 of the 12-cell program; Tal: "lets start with everything in week 1, i want it done today"): the frozen model ranks its needles but cannot threshold them; a linear gate fitted on half the haystacks at N=16 holds its per-frame accuracy at N=64 and on 7 of 9 unseen tasks; its read equals the oracle's and stays blind to order and count; Gemma shows the same fence cost; InternVL's readout is broken on VNBench
Program table `docs/VNBENCH_2026-10-09.md` ("The program after the morning review") = `~/.claude/plans/i-think-i-want-abstract-sparrow.md`. Ledger `outputs/scaleup/jobs.tsv` (175646-175967); ~41 GPU-h over 17 GPU jobs + 5 CPU fits (two insurance jobs and one cancelled job included, see cell 4). Cells 7-9 (synthetic needles on HERBench / MINERVA footage, the method row, variable N) deferred by Tal; 10-12 week 3 / pending. RESULTS.md untouched.
**Cell 1, self-gate (CPU; `experiments/self_gate.py` on the D regime's stored scores, 9,034 units; `s1u_unit/SELF_GATE_{lo,hi}.md`):** the literal "yes" (one global threshold) keeps 13% of the needles pooled (ret 0.99, ord and cnt recall 0.00-0.24). A within-question relative rule (keep every unit within 2 log-odds of the question's best) keeps 95% and drops 90% of the stored negatives, exact set on 78% of questions; the ranking ceiling (top-k with the true k) is 94% exact. No single margin fits every task (ord_insert2 exact 0.41, cnt_edit2 0.49 at max-2). Ranking is near-perfect; how many to keep is the gap: the label-free gate fails on calibration, not ranking.
**Cell 2 (code):** `evaluate.py --gate-npz` runs a fitted linear gate on the batched fenced path through the existing `keep` callable of `core/fastpath.py` (one forward: the slot state at the gate layer is z-scored, dotted with w, block kept if > 0; per row `n_evid`, `gate_fp`, `gate_fn`; report line `gate: exact set ...`); `gate_fit.py --save-gate / --save-layer / --train-groups-file / --leave-one-task-out`; `tests/test_gate_model.py` pins the rule to the legacy S8/S9 scoring (module = legacy layer - 1, bf16 capture). `--qids-file` now skips (with a `[rows]` line) qids absent from a planted / isolated split, which drops rows it cannot build at large N; strict everywhere else. 15 test files green.
**Cell 3, trained gate (capture 175646: planted N=16 21,600 frames + N=64 86,016 frames, fenced question-first, L12/20/24 slot states, 1h51; fits 175897-175901, 1-2 min each on `4h_0g`; `s2_gate/fits/`):**
- 2-fold by haystack, train N=16 only, test N=16 and 64 (`fold2_trainN16.json`): L20 per-frame acc **0.989**, recall 0.994, spec 0.989, AUC 0.999 (L12 0.974, L24 0.989). Per task the accuracy at N=64 equals the accuracy at N=16 to the third decimal (pooled 0.990 vs 0.989): the gate does not degrade with N; what grows is its false blocks per question (spec 0.97 on the two picture tasks).
- Leave-one-task-out at N=16 (`loto_N16.json`): L12 acc 0.972 / AUC 0.988, AUC 1.000 on 7 of 9 unseen tasks; the picture tasks are the exceptions (cnt_edit2 0.96, ret_insert2 0.99 at L12; at L20 cnt_edit2 recall 0.43, ord_insert2 spec 0.66): the ranking transfers across tasks, the threshold not fully (cell 1's calibration gap, smaller).
- Transfer N16 -> N64 on the same haystacks 0.999 / AUC 1.000 (footage leaks: by-N only). Saved gates `gate_L20_fit{A,B}.npz` (10,800 frames / 75 haystacks each, train acc 1.000; by-group held-out 0.995 / 0.999); L20 kept (legacy deployment layer; L24 ties; L12 = the task-transfer layer).
- **Gated ladder on the held-out fold** (fold A read with fit B, fold B with fit A; 675 rows each; N=16/32/64/128; batched path; `s3_model/native_mp151200/planted_N{N}/gated_fold{A,B}`, pooled by `curve_table.py` with `gated_fold*` -> `s3_model/GATED_MODEL.md`; jobs 175911/175912 for N=16 (+ N=32 fold A), 175966/175967 for the rest after the `--qids-file` fix): pooled **0.48 / 0.48 / 0.48 / 0.51** (1,350 / 1,349 / 1,344 / 1,198 rows) vs oracle 0.49 / 0.49 / 0.49 / 0.53 vs plain 0.79 / 0.76 / 0.72 / 0.69. By k: 0.93 -> 0.91 (k=1), 0.43, 0.25, 0.01 -> 0.00 flat (oracle 0.94 / 0.43 / 0.25 / 0.00). Ordering and counting within 1-2 points of the oracle at every N; retrieval pays for the false blocks: ret_insert1 0.99 -> 0.97 (oracle 0.99), ret_insert2 0.91 -> 0.87 (oracle 0.93), ret_edit1 1.00. Gate stats fold A / B: exact set 0.938 / 0.942 (N=16), 0.923 / 0.926 (32), 0.911 / 0.909 (64), 0.896 / 0.909 (128); mean false blocks 0.16 / 0.11 -> 0.36 / 0.26 -> 0.75 / 0.55 -> 1.18 / 0.81 (~1% of the blocks, linear in N, as spec 0.989 predicts); missed blocks 0.01-0.02 at every N; kept 3.0 -> 3.9 blocks for 2.9 true. The knockout stands on a real gate: fitted once on half the haystacks it reproduces the oracle ladder on the other half, and the fenced read behind either gate is blind to block order and count. Empty run dirs of the failed first attempt (no eval.csv) remain next to the real ones; `curve_table` takes the newest dir that has one.
**Cell 4, backbones (planted N=8/16/64, `--res lo` = one tile per frame, dense path; `vnbench/{gemma-3-12b,internvl3.5-8b}/{s1_eval,s3_oracle}/native/planted_N*/`, CURVES.md per backbone):** Gemma-3-12B parses (parse_fail 0.2-0.4% plain, 5% gated): plain **0.713 / 0.660 / 0.579** (N=8 n=1,246 / N=16 / N=64 n=1,344; by k: k=1 0.96 -> 0.92, k=2 0.86 -> 0.63, k=3-4 0.53 -> 0.36), oracle-gated **0.505 / 0.469 / 0.469** (n=1,344 at N=64, parse_fail 4.8%; by k: k=1 0.97 -> 0.97, k=2 0.35 -> 0.35, k=3-4 0.19 -> 0.19) = the Qwen shape (plain falls with N, the fenced gated read is flat and lower). N=64: 175663 TIMEOUT at 5 h with ~1,075 / 1,344 rows (eval.csv is written at the end; `scontrol` time extension denied) -> standalone 175910 done 16:02; 175664 projected past its 7 h -> standalone 175914 done 17:56 (05:42:57). InternVL3.5-8B is NOT interpretable: plain 0.408 (n=1,246) / 0.323 / 0.445 with parse_fail **0.49 / 0.58 / 0.37**, gated 0.418 / 0.384 (N=8/16) with 0.34 / 0.39: its answers open with prose ("Okay, let's figure out the order", "The image shows a coconut, which is") cut at 8 new tokens, under the non-thinking prefix, whereas on HERBench single-frame units it parsed 100%. The VNBench suffix does not hold it to a letter once there are many frames. Its N=64 gated cell (175666) was cancelled at 12:18 (16 s/row -> ~18:00 vs a 17:11 limit) and not resubmitted. Decision for Tal: a forced-choice readout (letter logits at the first answer token; model-agnostic, parse-free; new `evaluate.py` flag) or an InternVL answer prefix through `assistant_prefix` (core/), then ~8 GPU-h to redo its ladder.
**Cell 5, official circular score (`vnbench4` = all 4 option orders, 5,400 rows; `experiments/vnbench_circular.py`; `outputs/scaleup/vnbench4/qwen2.5-vl-7b/CIRCULAR_N{16,64}.md`):** uniform N=16 (175657, 1h26) overall **0.363** = retrieval 0.569 / ordering 0.291 / counting 0.229 (try-0 only 0.494 = the night's 0.49); uniform N=64 (175658, 5h22) overall **0.556** = 0.844 / 0.518 / 0.304 (try-0 0.668 = the night's 0.67). Published Qwen2-VL-7B (1 fps, 224 px): 69.1 / 12.4 / 20.0 = 33.8. At 64 frames the frozen 4-bit Qwen2.5-VL-7B beats that row by 22 points overall and on every family; the circular rule costs 11 points at N=64 and 13 at N=16 relative to try 0 (the option order moves about one answer in eight).
**Cell 6 (code):** `uniform_labels` is inside-interval for ranges (a <= t < b) and +-delta for points; tests. Only `verify`'s coverage column and the uniform in-view split read these labels.
**What week 1 adds to the story:** (i) the frozen model's own vote ranks needles almost perfectly but has no usable threshold (cells 1 and 3 agree); (ii) a linear gate on the slot state, fitted on half the haystacks at N=16, holds its per-frame accuracy at N=64 and on 7 of 9 unseen tasks: the gate is the cheap, transferable half of the method; (iii) the knockout now stands on that fitted gate, not on labels: 0.48 flat in N vs plain 0.79 -> 0.69, and the fenced read behind either gate cannot order or count (by k 0.93 / 0.43 / 0.25 / 0.01 at every N), so the trained read (cell 8) is the missing piece and the gate is ready for it; (iv) Gemma-3-12B repeats the two Qwen numbers (plain 0.71 -> 0.66 -> 0.58 at N=8/16/64, gated 0.51 -> 0.47 -> 0.47 at N=8/16/64: the fenced oracle read is flat and lower on a second backbone); InternVL is blocked by its readout, not by the mechanism.
Next: the InternVL readout decision; cells 7-9 when Tal releases the HERBench / MINERVA footage for synthetic needles; cells 10-12.

## [2026-10-12 09:30] VNBench week 2 COMPLETE (items 1-3 of "do 1-3 for now"; 8 jobs 177259-177544 + 4 smokes, 33.9 GPU-h on a packed-cluster night): the frozen two-pass read behind the fitted gate holds E's level at every N (0.87-0.88 vs plain 0.84 -> 0.69); the attention photograph shows the needle's share of frame mass falling as 1/N while the gated fence holds it fixed; a forced-choice letter readout unblocks InternVL and reproduces the Qwen shape
Ledger `outputs/scaleup/jobs.tsv` (177259-177544); smokes `outputs/_scratch/week2_smoke/` (176721, 177258, 177349, 177464). Code (uncommitted on `theory-2`): `evaluate.py --two-pass` (fenced scan with the gate -> `kept_sample()` -> `read_unfenced()`: the kept frames, in order, read in the official frames-first layout with full attention; one extra forward over ~3 frames) and `--readout letters` (`LetterReadout`: argmax over the offered letters of the best single-token spelling at the first answer position, `letter_margin` = best - second; `tests/test_readout.py`); `probe_attention.py --dataset vnbench` (M-RoPE q/k recapture at the answer row; MMReD path unchanged: anchor rows 0003834 / 0003841 reproduce the 2026-09-22 masses on 280/280 (qid, layer, head) within 0.022, seq_tokens 2756); `scaleup_cells.sbatch` STAGE=s4 + READOUT, `probe_attention.sbatch` video branch, `sbatch/smoke/smoke_week2.sbatch` (STEPS knob), `common.sh` TORCHINDUCTOR_COMPILE_THREADS=1. RESULTS.md untouched.
**Item 1, two-pass frozen method (cell 8 without training; `s4_method/native_mp151200/planted_N{N}/twopass_{foldA,foldB,oracle}`, pooled table `s4_method/TWOPASS.md`):** fold A rows read behind `gate_L20_fitB.npz`, fold B behind fit A (the week-1 gates, fitted on half the haystacks at N=16); 623 / 675 / 675 / 673 / 604 + 623 / 675 / 674 / 671 / 594 rows at N=8/16/32/64/128. Pooled **0.881 / 0.873 / 0.871 / 0.866 / 0.880** (fold A 0.883 / 0.886 / 0.884 / 0.878 / 0.881, fold B 0.880 / 0.859 / 0.858 / 0.854 / 0.879) vs the two-pass ORACLE (labels as the gate, same read) **0.885 / 0.877 / 0.878 / 0.877 / 0.891**, vs E frame@lo 0.880, vs the plain read 0.837 / 0.795 / 0.755 / 0.717 / 0.688, vs the fenced gated read of week 1 (same gate) 0.48-0.51. By k (fitted / oracle / plain at N=128): k=1 0.96 / 0.97 / 0.93, k=2 0.98 / 0.98 / 0.73, k=3-4 0.82 / 0.83 / 0.53, k=5-6 0.79 / 0.81 / 0.27, flat across N on every stratum. Per task at N=128 (fitted | oracle | plain | E): ret 1.00 / 0.98 / 0.91 | 1.00 / 0.99 / 0.95 | 1.00 / 0.99 / 0.85 | 1.00 / 0.99 / 0.95; ord 0.99 / 0.99 / 0.96 | 0.99 / 0.99 / 0.99 | 0.84 / 0.68 / 0.48 | 0.99 / 0.99 / 0.99; cnt_edit1 0.98 | 1.00 | 0.58 | 1.00; cnt_insert1 0.83 | 0.84 | 0.39 | 0.81; cnt_edit2 0.18 | 0.18 | 0.24 | 0.21. Gate stats (fold A / B): exact set 0.963 / 0.958 (N=8) -> 0.938 / 0.941 -> 0.923 / 0.923 -> 0.911 / 0.906 -> 0.896 / 0.911 (N=128); false frames per question 0.05 / 0.04 -> 1.18 / 0.79 (linear in N, ~1% of the fillers), missed 0.01-0.02 at every N; kept 2.7 -> 3.9 / 3.5 blocks for 2.9 true. Rows split by gate outcome (pooled): exact set **0.886-0.897 at every N** (1,197 -> 1,082 rows), false frames only 0.69-0.75 (32 -> 101 rows = 2.6% -> 8.7%), a missed needle 0.41-0.47 (15-19 rows). The whole gap to the oracle is the false frames, and the read tolerates most of them (a question with a wrong frame among the kept still answers at 0.7).
-> **The read step does not need training when the kept frames are read unfenced in the official layout.** Week 1's "the READ must be trained" was true of the fenced read (per-block position reset, question first): behind the same fitted gate it sits at 0.48 and cannot order or count; the two-pass read of the same kept blocks sits at E. The frozen model aggregates 1-6 frames perfectly (E) and fails only when the N-k fillers share the softmax; on real footage the gate's job is exactly to remove them, and once they are removed nothing has to be learned. Cost: one fenced forward over N frames (the batched gate path, 182 tokens per frame) + one unfenced forward over ~3 frames. Next cells: variant 2 of the read (kept frames at their original positions; `core/`), N=256 and the uniform protocol + circular score (the leaderboard-comparable method row).
**Item 2, attention photograph on real footage (`s5_photo/native_mp151200/planted_N{N}/{plain,gated}/`, 20 rows per task per N = 180 rows per cell, layers 12/16/20/24/27, mass at the answer row split into needle frames / filler frames / prompt + sink; `mass.csv` per (qid, layer, head), `samples.csv` first-token margins):** plain, L20 head-mean pooled over tasks: needle mass **0.030 / 0.019 / 0.011 / 0.008 / 0.005** at N=8/16/32/64/128, filler mass 0.032 / 0.050 / 0.059 / 0.073 / 0.091, prompt + sink 0.90-0.94 throughout. Per frame: a needle frame draws 0.015 -> 0.003, a filler frame 0.0058 -> 0.0007; the per-frame ratio needle / filler at L20 is **2.0 / 1.7 / 2.0 / 2.5 / 2.5** (row medians), so the needle's share of the frame mass is k*r / (k*r + N - k) with r ~ 2: it falls as ~1/N = the share law with e^s ~ 2 at the gate layer. Deeper layers are more selective and grow more so with N (L24 ratio 2.0 -> 5.8, L27 2.3 -> 7.1: at L27 a needle frame keeps 0.023 -> 0.012 while a filler frame falls 0.0083 -> 0.0010); the early layer is not (L12 1.0 -> 2.0). Gated (oracle fence, N=16 and 128): filler mass **exactly 0** at every layer, needle mass L20 **0.371 / 0.369** (L16 0.25, L27 0.19, L12 0.15, L24 0.10) = the same photograph at both N to three decimals (after the per-block reset the kept blocks are identical whatever N was) and 19x / 72x the plain read's needle mass at N=16 / 128; per task it rises with k (ret k=1 0.27-0.32, ord k=4 0.40-0.42, cnt k=6 0.46-0.51). First-token accuracy on the 20-row subsets: plain ord 0.95 / 1.00 / 0.70 (N=8) -> 0.90 / 0.70 / 0.50 (N=128), cnt_edit1 0.65-0.75 flat, ret 1.0; gated ret 1.0 / 1.0 / 0.9, ord and cnt 0.10-0.35 (cnt_edit2 0.50 at N=16) at both N = week 1's knockout on 180 rows. This is the share law's input on real footage (MMReD S10: s=0.30, C=8); fitting (s, C) per layer from `mass.csv` is a proposed CPU step, not done.
**Item 3, letter readout (`--readout letters`):** Qwen control on the dense plain path, N=8/16 (`s1_eval/native_mp151200/planted_N{N}/plain_letters`, 177360; `s1_eval/LETTERS_AGREEMENT.md`): **0.838 / 0.796** vs generated 0.837 / 0.795 on the same rows, row-level agreement **0.996 / 0.993**; letter margin median 4.2 on correct rows vs 0.6 on wrong ones. InternVL3.5-8B `--res lo`, dense path, parse_fail 0 everywhere (`internvl3.5-8b/{s1_eval/native/planted_N{N}/plain_letters,s3_oracle/native/planted_N{N}/gated_letters}`, `CURVES_LETTERS.md`): plain **0.803 / 0.781 / 0.734** at N=8/16/64 (by k 0.90 / 0.80 / 0.73 -> 0.87 / 0.82 / 0.71 / 0.19; per task ret 1.00 / 0.95 / 0.75 -> 1.00 / 0.94 / 0.63, ord 0.98 / 0.97 / 0.85 -> 0.94 / 0.95 / 0.77, cnt_edit1 0.65 flat, cnt_insert1 0.74 -> 0.45, cnt_edit2 0.27), oracle-gated **0.496 / 0.460 / 0.463** (ret 1.00 / 0.95 / 0.66 flat, ord 0.18-0.32 = chance, cnt 0.23-0.37; by k 0.86 / 0.33 / 0.25 / 0.04 at every N). The generated readout (week 1: 0.41 / 0.32 / 0.44 with parse_fail 0.34-0.58) is retired for InternVL. Three backbones now show the same two curves: plain falls with N (Qwen 0.84 -> 0.69, Gemma 0.71 -> 0.58, InternVL 0.80 -> 0.73) and the fenced oracle read is flat, lower (0.49-0.53 / 0.47-0.51 / 0.46-0.50) and blind to order and count.
**Operational:** a packed cluster (60 running + 60 pending on a100-public) saturated `/home` NFS: every python start took ~30 min (imports in state D, `rpc_wait_bit_killable`, GPU at 4 MiB), row loops ran at normal speed; the first smoke timed out in step 3 and the rest ran as STEPS subsets in three more smokes; n306 excluded. `TORCHINDUCTOR_COMPILE_THREADS=1` in `common.sh` removes the 300 s compile-worker shutdown at exit. Of the 33.9 GPU-h roughly 15 were import time.
Next (Tal decides): (a) share-law fit (s, C) per layer from the photo `mass.csv` (CPU); (b) two-pass at N=256 and under the uniform protocol + the circular 4-try score; (c) variant 2 of the read; (d) cells 9-12.

## [2026-10-13 12:30] VNBench week 3 (Tal 2026-10-12 "yeah do all three"; 6 jobs 178004-178014 + 3 smokes, 22.8 GPU-h): the share law holds C-free at the gate layer (e^s = 1.9) but the sink is a fixed-fraction absorber, not a constant weight; the two-pass read under the benchmark's own sampling rises to 0.84 at N=256 where the plain read turns down (0.65) and scores 0.677 circular at N=64 vs 0.556 plain / 33.8 published; variant 2 (kept frames at their original positions) loses what packing gained, most of all on counting (k=5-6 0.79 -> 0.17 at N=128)
Ledger 178004-178014 (177993 / 177994 cancelled: the first variant-2 build leaked GPU memory, decode outside inference_mode; fixed, memory flat 8.07 GB at rows 100 / 400). Code (uncommitted on `theory-2`): `experiments/share_law_fit.py`; `evaluate.py --two-pass-positions {packed,original}` (`Reader` dataclass, `original_index` / `full_prompt_inputs` / `positions_with_tail`, the read through core.fence.greedy_decode with a causal mask; tests in `tests/test_readout.py`); `scaleup_cells.sbatch` POSITIONS knob; `sbatch/smoke/smoke_week3.sbatch`; `sbatch/lib/splits/qids_vnbench4_fold{A,B}.txt`; sbatch skill decoder row. RESULTS.md untouched.
**Cell 1, share-law fit (`s5_photo/SHARE_LAW.md`, CPU on the week-2 cells):** the three-group law evid = k e^s / Z, nonevid = (N - k) / Z, other = C / Z, Z = k e^s + (N - k) + C, fitted per layer on 900 (row, N) observations, FAILS: C lands at 660-2,540 filler-equivalents and the per-N predictions miss (L20 nonevid 0.005 predicted vs 0.032 measured at N=8, 0.114 vs 0.091 at N=128); the gated cells contradict it too (k=1 needle share 0.289 measured vs 0.004 predicted). Reason: prompt + sink keep 0.90-0.94 of the mass at every N (frame mass 0.061 -> 0.096 from N=8 to 128, x1.6 for x16 frames): the sink is a fixed-fraction absorber, not a competitor at a constant weight. The C-free form, the needles' share of the FRAME mass = k e^s / (k e^s + N - k), fits L20 with **e^s = 1.94** (s = 0.66; measured / law 0.501 / 0.482, 0.299 / 0.293, 0.183 / 0.162, 0.109 / 0.084, 0.058 / 0.042 at N=8..128), L16 1.50, L12 1.02 (no selectivity). The deep layers do not follow one s: L24 e^s 2.85, L27 measured 0.146 vs 0.066 law at N=128 (the needle / filler per-frame ratio grows 2.3 -> 7.1 with N; the needle share decays ~N^-0.5 there). On VNBench the gate layer gives a needle frame twice a filler frame's weight; MMReD's S10 (s = 0.30, C = 8) used the three-group accounting that fails here.
**Cell 2a, two-pass under the uniform protocol (the official grid, try 0, fitted gate, folds pooled, 1,350 rows; `s4_method/TWOPASS_UNIFORM.md`; 178004 / 178005):** **0.508 / 0.737 / 0.823 / 0.836** at N=16 / 64 / 128 / 256 vs plain 0.49 / 0.67 / 0.68 / 0.65. Coverage (>= 1 needle frame sampled) 0.67 / 0.95 / 0.99 / 1.00 bounds the low end: at N=16 the gate keeps 1.8 blocks because most needles are out of view and the read sits at plain's level. From N=64 the curve keeps rising while the plain read flattens and turns down; at N=256, every needle in view, 0.836 vs 0.646 (+19), by k 0.97 / 0.96 / 0.76 / 0.63 vs 0.94 / 0.71 / 0.50 / 0.24; per task ret 1.00 / 1.00 / 0.92, ord 0.98 / 0.94 / 0.88 (plain 0.80 / 0.51 / 0.43), cnt_edit1 0.84 (0.60), cnt_insert1 0.72 (0.32), cnt_edit2 0.25 (0.30). The grid's side effect: at 6.4 fps (N=256 on a 40 s video) a 1 s needle covers 6-7 sampled frames and the per-frame gate keeps the run: kept 7.3 / 14.5 / 28.9 blocks for 2.9 needles at N=64 / 128 / 256, exact set 0.82 / 0.66 / 0.51 (false blocks 0.6-3.0 and missed labelled frames 0.1-0.7 per question; a missed frame is harmless when the needle's other frames are kept). Retrieval and ordering tolerate the runs; counting pays: cnt_edit1 0.84 and k=5-6 0.63 vs 0.98 / 0.79 on the planted ladder with one frame per needle. A run-merge rule (one frame per second of kept run; a naive adjacent merge would swallow back-to-back needles 1 s apart) is Tal's call.
**Cell 2b, the circular four-try score (all option orders, uniform N=64, folds pooled, 5,400 rows; `outputs/scaleup/vnbench4/qwen2.5-vl-7b/CIRCULAR_TWOPASS_N64.md`, pooled csv next to the fold dirs; 178006 / 178007):** **0.677** = retrieval 0.849 / ordering 0.744 / counting 0.438 (try 0 alone 0.737) vs the plain read 0.556 = 0.844 / 0.518 / 0.304 (week 1) vs published Qwen2-VL-7B 33.8 = 69.1 / 12.4 / 20.0. Per task circular: ret 0.867 / 0.880 / 0.800, ord 0.787 / 0.760 / 0.687 (plain 0.727 / 0.560 / 0.267), cnt 0.667 / 0.547 / 0.100 (plain 0.453 / 0.333 / 0.127). Gate on the four-try rows: exact 0.82 / 0.80, kept 7.3. The frozen model + the fitted gate + the plain read of the kept frames is +12 points over the same model's dense read and twice the published row; ordering gains most (+23). N=256 circular (~26 GPU-h) not run, pending the merge-rule decision.
**Cell 3, variant 2 of the read (`--two-pass-positions original`: the same kept frames under the same causal attention, every token at the position it had in the full N-frame prompt; `s4_method/TWOPASS_POSITIONS.md`; 178013 / 178014; planted N=8..128, folds pooled):** **0.880 / 0.862 / 0.842 / 0.820 / 0.819** vs packed (variant 1) 0.881 / 0.873 / 0.871 / 0.866 / 0.880 vs plain 0.837 / 0.795 / 0.755 / 0.717 / 0.688. k=1 unchanged (0.97 at every N), k=3-4 0.81 -> 0.76 (packed 0.82), **k=5-6 0.74 / 0.48 / 0.27 / 0.17** at N=16 / 32 / 64 / 128 (packed 0.78 / 0.78 / 0.76 / 0.79; plain 0.46 / 0.35 / 0.29 / 0.27). Per task at N=128: cnt_edit1 0.79 (packed 0.98), cnt_insert1 0.56 (0.83), ord 0.97 / 0.95 / 0.90 (0.99 / 0.99 / 0.96), retrieval unchanged. With ZERO filler tokens in the context, spreading the kept frames to their original positions (and the question to its original distance) reproduces the high-k counting collapse of the plain read; at k=5-6 it is as bad as the dense read of all N frames. Packing is what the two-pass read gains: the collapse of counting in N rides on the positional spread of the needle frames (M-RoPE distance between the frames and to the question), not only on the fillers' attention mass. Caveat: positions with empty gaps are out of distribution in their own way (no training prompt has them), so variant 2 bounds the positional effect from above; the clean split (packed frames with the question at its far position; spread frames with the question adjacent) is a cheap follow-up (~3 GPU-h per arm).
**Operational:** the first variant-2 build ran core.fence.greedy_decode outside torch.inference_mode(): GPU memory grew ~30 MB per row (OOM after ~200 rows at N=16 in the smoke; 23-25 GB after 575 rows at N=8 in the real jobs, cancelled), fixed and probed (8,068 -> 8,072 MiB between rows 100 and 400); decoder row in the sbatch skill. `--qids-file` pins the rows whatever --per-qtype says, so smokes with a fold file read 9-row files under outputs/_scratch/week3_smoke/.
Next (Tal): N=256 circular (as is, or behind a run-merge rule); the positions follow-up; cells 9-12.

## [2026-10-14 17:30] Gate design after the peer meeting: three CPU transfer fits (181599-181601, 4h_0g, minutes each) + the design brief `docs/GATE_DESIGN_2026-10-14.md`
Tal (peer meeting 2026-10-14): the gate is supervised and per frame; how do Sparse RAG and others train theirs; does the gate need the 7B;
how to handle relevance that depends on another frame; fine-tune the reader or not; the professor's one-pass soft significance vector.
Eight web-verified literature lenses + a six-proposal design panel with a hostile critique each (`docs/gate_design_2026-10-14/`); verdict and
ladder in the brief. RESULTS.md untouched. The one new measurement, the cross-dataset transfer of the existing L20 probe (no refit, `gate_fit.py
--train-runs/--test-runs`, group = video):
- **VNBench (planted N=16, 21,600 frames, construction labels) -> HERBench isolated N=8..128 (human intervals, real footage, 81,512 frames)**
  `outputs/scaleup/herbench/qwen2.5-vl-7b/s2_fit/vnbench_to_herbench.json`: L20 pooled AUC 0.712; **TSO 0.873 / SVA 0.879, flat at every N
  (0.871-0.888)**, specificity 0.77-0.79 / recall 0.80-0.82 at the trained threshold; AGAR/AGBI/AGLT 0.55-0.57, MEGL/MPDR 0.50 (as in-domain).
  In-domain 5-fold reference 0.91 (TSO/SVA); question-blind 0.53-0.57; chance 0.50. A splice/overlay detector would sit at chance here.
- **HERBench planted N=8+16 (12,624 frames; includes an 80-frame 09-25 smoke capture) -> VNBench planted N=16/64 (107,616 frames)**
  `outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/fits/herbench_to_vnbench.json`: L20 pooled AUC 0.821; subtitle needles cnt_edit1 0.989,
  ord_edit1 1.000, ret_edit1 1.000; inserted pictures ret_insert1 0.664, ret_insert2 0.684, ord_insert1 0.834, ord_insert2 0.778,
  cnt_insert1 0.774; cnt_edit2 0.593; specificity 0.63-0.98 / recall 0.20-1.00 by task (the threshold does not transfer across needle kinds).
  L24: ret_insert1 0.998, ret_insert2 0.901, cnt_insert1 0.938 (pictures read better one layer deeper).
- **MMReD diag N=8+16 train (28,800 frames, renders) -> VNBench N=16/64**: `.../fits/mmred_to_vnbench.json`: L20 pooled 0.587 (edit needles
  0.91 / 0.98 / 0.62; inserted pictures 0.23-0.51); L12 everything "yes" (spec 0.00).
Reading: the probe's direction is question-conditioned relevance (it transfers to human evidence on footage with no splices and from real
evidence to synthetic edits at AUC 1.0), ranking transfers across footage and needle kinds, the threshold does not (LOTO within VNBench already
showed spec 0.66-0.90 at AUC ~1). Same pattern as the label-free rankers: ranking is cheap, calibration is what the labels buy. Caveat:
VNBench captures at max_pixels 151,200, HERBench at native resolution.
Also re-run today (CPU, `outputs/_scratch/gate_design_1014/nav_sim.py` on the stored D-regime verdict scores, 9,034 units): the panel's
null-anchored midpoint rule on the model's own yes/no gives pooled recall 0.89 / rejection 0.95 / exact set 0.77 / false k=0 on 8% of questions
(ord_insert1/2 recall 0.69, 26-28% false k=0; 2.5-6 leaked haystack frames per question at N=128): the same ROC as the max-2 rule of cell 1.
**Design verdict (brief section 3):** keep the pointwise L20 probe + hard threshold + merge rule + frozen packed re-read; add the label-source
table, kept-frame accounting (false frames per question, exact-set rate, leak curve), the per-task relational table, and four cheap cells
(VNBench fenced_qlast control 0.5 GPU-h; judge recapture + reader-derived labels on the same probe 0.5 GPU-h; 3B fenced-slot probe 2 GPU-h;
time-boxed anchored relational cell 3 GPU-h); reader stays frozen, LoRA reader = labelled row, enumeration-format counting cell for the
ceiling. The professor's one-pass soft vector is refuted ingredient by ingredient by D4 (0.51 / 0.84 / 0.975), SOFTGATE and the week-3
positions ablation. Nothing submitted beyond the three CPU fits; GPU cells await Tal's OK.

## [2026-10-14 19:00] Week-3 cell 4 (read-geometry ablations, 181245-181254) and the Qwen2.5-VL-32B counting ceiling (181256) landed
**Read geometry (same fitted gate, same kept frames, folds pooled, planted; `s4_method/native_mp151200/planted_N{16,64,128}/twopass_*`):**
packed two-pass (reference) 0.873 / 0.866 / 0.880 at N=16/64/128; **fenced read of the packed kept frames (no cross-frame attention) 0.473 / 0.470 / 0.507**;
block-0 positions + fenced 0.488 / 0.486 / 0.523; + timestamp captions 0.491 / 0.491 / 0.525; packed frames with the question at its far
original distance 0.882 / 0.859 / 0.858; frames spread to their original positions with the question adjacent 0.858 / 0.827 / 0.819
(= variant 2's 0.862 / 0.820 / 0.819). Per task at N=128 (ord x3 | cnt_edit1, cnt_insert1): fenced 0.26 / 0.17 / 0.25 | 0.28 / 0.28;
packed-far-question 0.98 / 0.95 / 0.92 | 0.91 / 0.73; spread-adjacent 0.99 / 0.97 / 0.89 | 0.79 / 0.53; packed 0.99 / 0.99 / 0.96 | 0.98 / 0.83;
retrieval 0.89-1.00 under every geometry. Reading: ordering and counting need the kept frames to ATTEND TO EACH OTHER (the fence alone,
with packed distinct positions, puts ordering at chance and counting at 0.28; timestamps do not rescue it) AND to sit at packed
frame-to-frame distances (spreading costs counting 0.83 -> 0.53 on inserted images); the question's distance costs little. The week-1
attribution of the fenced read's blindness to the position reset alone is corrected: the fence (no cross-frame attention) is the first
cause, the positional spread the second. Any one-forward variant of the method must give the kept frames both; the two-pass read is the
minimal form (N question-conditioned block forwards + one joint O(k) read).
**32B counting ceiling (E regime, needle frames only, lo res, 450 rows; `vnbench/qwen2.5-vl-32b/s1u_unit/E_frame_lo/`, 14 min):**
overall 0.762: cnt_edit1 0.993, **cnt_insert1 0.953 (7B 0.81)**, cnt_edit2 0.340 (7B 0.18-0.21); by k: k=1 0.955, **k>=5 0.971 (7B k=5-6
0.58-0.69)**. The inserted-image counting wall moves with reader size; counting objects inside images barely does. A 32B two-pass would
lift the counting family to roughly 0.76 try-0 on these three tasks, not to the 0.9s, unless cnt_edit2 is addressed. RESULTS.md untouched.

## [2026-10-14 21:35] GATE SPRINT (24 h autonomous; Tal "ok go ahead with the full plan"; brief `outputs/scaleup/GATE_SPRINT_24H_2026-10-14.md`)
Cells A1 (28-layer capture) · A2 (VNBench fenced_qlast control) · A3 (MINERVA planted N=16 capture + probe) · B1 (Qwen2.5-VL-3B
fenced-slot capture, 36 layers) · C1 (rank-and-extend 300 rows N=64) · D1 (union fit LODO) · D2 (logistic vs MLP vs concat) ·
D3 (leak curve) · D4 (segmentation stats) · E1 (CPU fits). Budget <= 9 GPU-h. Cluster at T+0: 0 free GPUs on every partition
(all pending on Resources). Job ids and outcomes appended below as they land.
- [T+1:40, 23:15] Submitted: A1 181990 (28-layer capture) · A2 181991 (fenced_qlast control) · A3 smoke 182002 + capture 182003
  (first attempt 181992/181993 died: stage_video copies pool.tar = 512 px, MINERVA frame_set is native -> STAGE_DATA=0 reads
  data/minerva/pool_native on /rg as the s3_oracle runs did) · B1 smoke 182007 + capture 182008 (Qwen2.5-VL-3B spec added to
  core/backbones, 16/16 tests green, weights in the HF cache) · C1 smoke 182005 + run 182006 (evaluate.py --two-pass-extend:
  LinearGate keeps per-block scores, rank_and_extend reads top-4..16 until 2 unchanged answers; fold A rows, 34/task, gate fit B)
  · CPU: D1 181995/181996, D2 181997/181998 (gate_fit --model mlp / --concat-layers), D4 182001. Cluster: 0 free GPUs, all GPU
  jobs pending on Priority/Resources.
- **D3 DONE (`s4_method/LEAK_CURVE.md`, CPU):** fitted gate, planted: false frames/question 0.05 / 0.13 / 0.31 / 0.64 / 0.99 at
  N=8..128 (linear in N), missed 0.01 flat, exact set 0.961 -> 0.903; accuracy of exact-set rows 0.886-0.897 at every N; rows
  with 1 leak 0.75-0.94 (n 20-41), 3+ leaks 0.63, a missed needle 0.41-0.47. Per task the leaks sit on the picture needles:
  cnt_edit2 1.10 / ord_insert2 1.00 / ret_insert2 0.72 / cnt_insert1 0.51 false frames per question vs <= 0.21 on the edits.
  Uniform grid: true frames/question 1.8 -> 28.7 (runs), exact set 0.934 -> 0.515, so at N=256 the 1 s merge is what holds 0.836.
- **D4 DONE (`s2_gate/segments/*.md`, CPU):** label-free change points on the block states (d_t > mean + z sd per question).
  VNBench planted N=64, slot L20, z=1, cap 4: M/N 0.31, boundary recall 0.983, evidence purity 0.979, mixed segments 0.003 -> a
  needle gets its own segment (the kill rule's >= 0.9 is met; L12 0.916 / 0.914; z=2 drops recall to 0.86, z=3 to 0.38). At
  N=16 the per-question statistics are too thin (recall 0.73). HERBench uniform N=64 (real footage, interval labels): boundary
  recall 0.11-0.24, evidence purity <= 0.17 at every layer, slot or pool -> human evidence intervals are NOT visual change
  points. Verdict: segmentation solves the dense-grid duplicates on spliced needles, not action duration on real footage; the
  caveat that the slot state is question-conditioned (so the VNBench cuts are partly relevance) stands until a SigLIP row.
- **D2 partial (`s2_gate/fits/head_*.json`):** 2-fold by haystack (train N16, test N16+64): MLP L20 acc 0.9912 / AUC 0.9995,
  L24 0.9925, concat 12+20+24 logistic 0.9827, concat MLP 0.9917 vs the logistic L20 0.989 -> in domain the head is not the
  limit (+0.2 pt at most, concat hurts the logistic). Leave-one-task-out, logistic L12 0.9716 / L20 0.9335 / L24 0.9444 (acc),
  MLP L12 0.9784 / L20 0.9584 / L24 0.9663: the MLP transfers to unseen tasks better by 0.7-2.5 points (L20 cnt_edit2 AUC
  0.80 -> 0.91; AUC +0.009 at L20, +0.018 at L24) — the pre-registered "<= +0.005 AUC" fails at L20/L24, holds at L12; by the
  switch rule the head gets a week-3 cell. L12 remains the best transfer layer under either head.
  D4 caveat (frame spacing): HERBench uniform N=64 puts frames 2.4 s apart on the trailer tasks (median 152 s videos) and
  13-15 s apart on the egocentric tasks (829-932 s), so nearly every adjacent pair is a different shot and the per-question
  z-rule cannot single out the evidence boundaries; VNBench at N=64 is ~0.6 s apart (dense). A fair HERBench segmentation
  test needs a >= 1 fps grid (the N=256 pool_judge capture covers 51 k frames of 200 rows: the follow-up, not run tonight).
- [T+2:30] A3 smoke 182002 COMPLETED (2 min on n309; 12 rows x 16 frames, pos rate 0.19, 12 qtypes): the MINERVA planted
  capture path works from /rg; 182003 (full) pending. C1b added: evaluate.py --extend-rank judge rides the per-block yes/no
  judge on the scan (fenced_forward judge_ids/judge_vocab; log P(yes) - log P(no) over the JUDGE_WORDS spellings) so the
  ranking carries no label; smoke 182009, run 182010 (same rows and stop rule as C1). GPU budget now 9.0 h committed.
- **D2 DONE:** leave-one-task-out concat 12+20+24: logistic 0.9527 / AUC 0.9762, MLP 0.9717 / 0.9590 (its AUC drops: the
  wide head overfits the unseen task's score scale). Verdict: in domain no head beats the L20 logistic by more than 0.3 pt;
  across tasks the best row stays the L12 logistic (0.9716 / 0.9879), the MLP lifts L20 / L24 by 1-2.5 pt, concat helps
  the logistic at L20 but never reaches L12. The head is not the calibration fix; the layer is a bigger lever than the head.
- [T+2:35] C1 smoke 182005 (n322) and C1b smoke 182009 (n312) are running ALL 673 fold-A rows at N=64: evaluate.py takes
  --qids-file before --per-qtype, so the 1-row cap never applied. 50 rows in 231 s (4.6 s/row) -> ~55 min, inside their
  1:30 walltime, so they ARE the C1 / C1b runs (output under outputs/_scratch/gate_sprint_1014/c1_smoke, c1b_smoke); the
  duplicate full runs 182006 / 182010 cancelled (2 GPU-h back). A1 181990 moved off rtx6k/h200 (pending reason "nodes
  DOWN/DRAINED/reserved"). D1 union 5-fold pooled: L12 0.868 / AUC 0.932, L20 0.937 / 0.974 (per-dataset rows pending).
- **D1 DONE (`s2_gate/fits/union_5fold.json`, `indomain_*`, `lodo_*`, tables `UNION_L20.md` / `LODO_L20.md`):** ONE probe + ONE
  threshold fitted on VNBench planted N16 + HERBench native isolated N16 + MMReD N8/16 (66,832 frames, 45 question types,
  5-fold by video) reproduces every dataset's own operating point at L20 (frame-weighted recall / specificity): VNBench
  0.983 / 0.988 (in-domain 0.994 / 0.993), HERBench 0.540 / 0.849 (0.530 / 0.862), MMReD 0.962 / 0.969 (0.972 / 0.978);
  per task the union fit is within 0.02-0.05 of the in-domain fit everywhere (e.g. TSO 0.80 / 0.89 both, cnt_edit2 0.96 /
  0.97 vs 0.99 / 0.98, first_app 0.87 vs 0.94 recall). The pre-registered "specificity within 0.05" holds. Leave one
  dataset OUT and the shared threshold breaks: VNBench from HER+MMReD 0.580 / 0.668, HERBench from VN+MMReD 0.917 / 0.214,
  MMReD from VN+HER 0.550 / 0.286 (the ranking survives, the cut does not: the known transfer result). Reading: calibration
  is a label-coverage problem, not a per-dataset one — a single gate serves every dataset whose labels it has seen, so the
  paper's gate can be one probe for all three benchmarks; an unseen dataset still needs its labels (or the threshold-free read).
- [T+3:00] B1 smoke 182007 COMPLETED (2 min, n312): Qwen2.5-VL-3B on the batched fenced path, 9 rows x 16 frames, X [144, 36,
  2048] finite -> 182008 (full) pending. E1 fit jobs queued with afterok dependencies on their captures: 182041 (layers, A1),
  182042 (qlast, A2), 182043 (MINERVA, A3), 182044 (3B, B1); the e1 script resolves the capture dir by its layer count.
- [T+3:10, 2026-10-14 22:45] Tal: "i give you permission to continue researching and gaining insights and doing follow up
  experiments for the next 24 hours, i dont want you to stop researching" -> the T+20 submission cutoff is lifted and
  follow-up cells are authorised through 2026-10-15 ~22:45; each one is recorded here with its reason before it runs.
  Follow-ups queued now: F5 segmentation on the HERBench uniform N=256 pool_judge capture (frames 0.6-3.6 s apart: the dense
  grid D4 lacked; CPU) · F10 VNBench planted N16 capture WITH the per-block judge (gate_capture --judge, 0.5 GPU-h) so the
  label-free ranking's AUC / recall@spec99 inside the fenced scan is measured next to the probe (gate_fit's JUDGE pseudo-layer).
- [T+3:25] F3 queued, "one gate, three benchmarks": the union probe saved as gates (182066, CPU: gate_L20_union.npz,
  gate_L12_union.npz) and the FIRST two-pass reads on real footage: HERBench planted N=64 at 1 MP (pinned 582 rows) oracle
  182067 / union gate 182068; MINERVA planted N=64 at 1 MP (pinned 491 rows) oracle 182069 / union gate 182070; VNBench planted N=64 all
  rows with the union gate 182071 (vs the fold gates' 0.866). Reason: s4_method never ran on HERBench or MINERVA, so the method's
  read on real footage is unmeasured, and the union fit (D1) says one gate can serve all three. ~8 GPU-h, 4d_1g.
- **F5 DONE (`s2_gate/segments/herbench_uniform_N256_{slot,pool}.md`, 182062):** the dense HERBench grid (uniform N=256, 200
  trailer rows TSO/SVA, ~0.6 s apart) helps only a little: slot L20 z=1 boundary recall 0.32, evidence purity 0.44-0.52 (N=64:
  0.24 / 0.17); the content-side pool feature is worse (0.13 / 0.23-0.34). The LM's block states, even pooled over the image
  tokens, do not expose the shot structure that the human evidence intervals follow; the VNBench result (0.98) is the splice
  contrast plus question relevance, not generic segmentation. Design consequence: event units must come from a vision-side
  signal (SigLIP / shot detection), never from the question-conditioned LM states -> follow-up F6 (SigLIP embeddings of the
  same frames, same statistics).
- [T+3:40] F6 queued (182077, 24h_1g, ~1 GPU-h): `siglip_embed.py` writes SigLIP-B (google/siglip-base-patch16-224, cached)
  frame embeddings in the capture format; `segment_stats.py` then scores the vision-side change points on the same rows
  and labels as D4/F5 (VNBench planted N64; HERBench uniform N256 TSO/SVA and N64 all tasks). Local smoke: 2 rows ok.
- [T+3:55] F7 queued (the "95 path" reader swap): evaluate.py --kept-from re-reads stored kept sets with another backbone,
  no scan; the 32B (4-bit, mp151200) reads the 7B fitted gate's kept frames (folds A+B, planted N=64: 182084) and the
  oracle's (182085), 7B smoke 182083 first. Prediction: counting family up (cnt_insert1 0.83 -> ~0.95, cnt_edit2 0.18 -> ~0.34),
  pooled 0.87 -> ~0.91; the gate's leak cost unchanged. ~4 GPU-h.
- **C1 DONE (182005, 46 min, n322; `_scratch/gate_sprint_1014/c1_smoke/.../twopass_extend_foldA/20261014_215948_*`, table
  `s4_method/EXTEND_C1.md`):** rank-and-extend (gate-score ranking, start 4, stop after 2 unchanged, cap 16) on the 673 fold-A
  rows at planted N=64: **0.844 [0.816, 0.869] vs 0.878 thresholded** (same rows, same gate): -3.4, outside the 2-point pass
  mark. Per task vs threshold: ret 1.00 / 1.00 / 0.93, ord 1.00 / 0.97 / 0.92 (at or above), cnt_edit1 **0.77 vs 0.98**,
  cnt_insert1 0.76 vs 0.83, cnt_edit2 0.24. Mechanism: 579 / 673 rows stopped at the first chance (3 reads, 6 blocks kept
  for 2.9 needles), and all 17 wrong cnt_edit1 rows SAW the gold count at an earlier read and lost it as blocks were added
  (count = k + leaks / B: stability under extension rewards saturation, not truth). Retrieval and ordering tolerate the
  extra blocks; counting does not. The threshold-free gate is out for counting as designed; the rule, not the ranking,
  failed. Follow-ups C1c / C1d: start from 1 block (patience 2 / 3) so counting stops near k.
- **A2 DONE — KILL RULE FIRED (181991, 14 min on n315; capture `s2_gate/native_mp151200/planted_N16/fenced_qlast/20261014_224310_181991`;
  fit 182042 `fits/qlast_control_fold2_N16.json`):** the QUESTION-BLIND fenced control on VNBench (frames before the question,
  each block sees only its own frame) reads the needles at **L12 acc 0.953 / AUC 0.997, L20 0.946 / 0.996, L24 0.941 / 0.996**
  (2-fold by haystack, 21,600 frames). Pre-registered prediction was AUC < 0.65 (MMReD question-blind 0.49, HERBench 0.53-0.57);
  it is 0.997. Reading: VNBench needles are spliced inserts that the model's state separates from the haystack WITHOUT the
  question (a splice / inserted-picture detector); the question adds the last 2-4 points (question-first 0.974 / 0.989 at
  L12 / L20). Consequences: (1) the VNBench per-frame gate accuracy is mostly artifact detection, which is why it transfers
  across the nine VNBench tasks (they share the splice); (2) the question-conditioned relevance claim must rest on HERBench
  / MMReD / MINERVA, where the blind control is at chance; (3) the two-pass "E flat in N" result stands as a read result
  behind a near-oracle gate, but VNBench cannot by itself distinguish relevance gating from splice detection at the
  pipeline level -> follow-up F8: deploy a question-blind gate in the two-pass read (fold A rows, N=64) against 0.878;
  (4) the union fit's VNBench rows were the easy part for the wrong reason; the HERBench and MMReD rows carry the claim.
  Flagged for Tal: this changes the wording of every VNBench gate sentence in the brief.
  Question-blind LOTO (same fit job): L20 acc 0.982 / AUC 0.989 and L12 0.977 / 0.962 — HIGHER than the question-first LOTO
  (L20 0.934): the question-conditioned state carries task structure that hurts cross-task transfer on VNBench, the blind
  state carries the splice uniformly. F8 queued: blind gates saved (182100), two-pass behind the blind L20 gate on fold A at
  N=64 (182101, vs 0.878).
- **C1b DONE (182009, 57 min, n312; `_scratch/gate_sprint_1014/c1b_smoke/...twopass_extend-judge_foldA/`, table
  `s4_method/EXTEND_C1b_judge.md`):** the fully label-free variant (blocks ranked by the model's own in-scan yes/no log-odds,
  same start-4 / patience-2 rule) on the same 673 fold-A rows at N=64: **0.814 [0.785, 0.844] vs 0.878 thresholded, 0.844
  gate-ranked**. Two losses stack: the over-read of counting shared with C1 (558 / 673 rows end at 6 blocks), plus a
  ranking loss the gate does not have — missed needles per question 0.16 (gate-ranked 0.01), concentrated on the inserted
  pictures: ord_insert2 26 / 75 rows miss a needle inside the top 6 (0.747 vs 0.973), ord_edit1 11, ord_insert1 7;
  retrieval is intact (1.00 / 1.00 / 0.95: the top-1 block is the needle). Reading: the model's verbal yes/no ranks edits
  well and inserted pictures poorly in the fenced scan, the same weakness the self-gate had in the isolated regime (max-2
  rule ord_insert2 exact 0.41); F10 (judge capture) will put an AUC per task on it. Verdict for the paper: ranking by the
  probe is worth ~3 points over the model's own verdict, and the threshold is worth ~3.4 points over answer-stability;
  "label-free ranking, supervised threshold" is the honest claim, with C1c / C1d testing whether a start-from-one rule
  recovers counting.
- **A1 DONE (181990, 21 min, n322; capture `.../planted_N16/fenced_qfirst/20261014_224806_181990` 28 layers 4.0 GB; fit 182041
  `fits/layers28_fold2_N16.json`, table `fits/LAYER_SWEEP.md`):** 2-fold by haystack, every decoder layer: AUC >= 0.99 from
  LAYER 1 (0.9905) and 0.999 from layer 13 on; accuracy 0.926 (L1) -> 0.947 (L4) -> 0.973 (L7) -> 0.985 (L14) -> 0.991 (L17)
  and flat to L28 (0.992, the maximum, with L26 0.992 and L20 0.990). No peak, no decline in the last layers: the
  pre-registered "drop >= 0.005 by L28" fails and "later is better" holds weakly (+0.2 pt L20 -> L28). Read with A2: a
  signal separable at AUC 0.99 in layer 1 is the splice artifact, not relevance, so this sweep says where the ARTIFACT is
  readable, not where relevance is; the relevance layer sweep needs a dataset whose blind control is at chance -> F9 queued:
  28-layer captures on MMReD seq8 / seq16 train (182109 / 182110) and HERBench native isolated N16 (182111), plus the
  MINERVA question-blind control capture (182112). Early-exit depth for the VNBench gate: any layer >= 17 (0.991+).
- MINERVA probe (182043, running; 5-fold by video, 18,256 frames): pooled AUC 0.62 (L12) / 0.64 (L20) — near chance pooled;
  per-qtype rows pending. Context from the UNIT table: MINERVA evidence labels are regex-parsed points ("lower bound") and the
  evidence-only read lifts T 0.19 -> 0.42 at best, so the labels are coarse and the frames hard; the per-qtype split (cause /
  counterfactual vs object / reading) decides whether anything relational can be read off this dataset.
- **A3 DONE (182003 capture 21 min; fit 182043 42 min; `minerva/qwen2.5-vl-7b/s2_fit/planted_N16_{5fold,loto}.json`,
  `vnbench_to_minerva.json`):** the pointwise probe on MINERVA planted N=16 (1,141 rows, 18,256 frames, regex point labels)
  is weak for EVERY question type: 5-fold by video L20 AUC 0.64 pooled, per type 0.57-0.70 (situational_awareness 0.70,
  counterfactual 0.68, reading 0.67, object_recognition 0.67 ... counting 0.62, temporal_reasoning 0.59, cause_and_effect
  0.58, goal_reasoning 0.57); recall 0.3-0.6 at specificity 0.77-0.80; leave-one-task-out identical (0.65); the VNBench-
  trained probe transfers to it at the same 0.63. Reading: the relational types (cause, temporal, goal) are the lowest, but
  by 0.05-0.1 AUC inside a dataset where nothing is read well, so MINERVA cannot separate "relational" from "the label marks
  a frame the state does not distinguish" (its labels are regex-parsed points, "lower bound", and the evidence-only read lifts
  the question-only baseline from 0.19 only to 0.42). The pre-registered ">= 0.85 on object / event rows" fails. The relational
  row stays unmeasured; the blind control (182112, running) says whether the 0.64 is question-conditioned at all, and F3c/d
  (two-pass oracle / union gate on MINERVA) say whether the kept frames help the read regardless of the probe.
- **F10 DONE (182063 capture 28 min, `.../planted_N16/fenced_qfirst_judge/20261014_232403_182063`, J [21600, 6]; fit 182133
  `fits/judge_inscan_fold2_N16.json`):** the model's own yes/no INSIDE the fenced scan (question in the prefix, judge line after
  the frame) ranks at AUC 0.960 pooled vs the probe's 0.999 on the same blocks; recall at specificity 0.95 is 0.78 (probe
  1.00) and at 0.99 it is 0.45. Per task (judge AUC / rec@spec95): retrieval 1.00 / 1.00 on the edits and ret_insert1,
  ret_insert2 0.956 / 0.79; counting 0.98 / 0.87-0.93; ordering ord_insert1 0.99 / 0.98 but ord_edit1 0.97 / 0.76 and
  ord_insert2 0.93 / 0.54. This is C1b's missed-needle pattern measured directly: the verbal verdict ranks inserted pictures
  in ordering questions badly, the probe does not. The slot probes on this capture reproduce the plain ones (L20 0.990 /
  0.999), so the judge line after the frame does not disturb the gate's state. Label-free ranking inside the scan costs
  0.04 AUC pooled and up to 0.07 on the weakest task; the "label-free ranking" claim must quote these numbers.
- **B1 (182008 capture 17 min, n322; fit 182044 `vnbench/qwen2.5-vl-3b/s2_gate/fits/layers36_fold2_N16.json`, LOTO running):**
  Qwen2.5-VL-3B, same fenced question-first layout, same frames (mp151200), same labels, every one of its 36 layers, 2-fold by
  haystack: a real peak at layers 22-28 (acc 0.985-0.987, AUC 0.9986-0.9987; best L27 0.9869 / 0.9986) with a decline after
  L31 (L36 0.971 / 0.9963) — the 3B shows the late-layer drop the 7B does not. Against the 7B (L20 0.990 / 0.9990, L28
  0.992 / 0.9993) the 3B's best layer is 0.3-0.5 pt of per-frame accuracy and 0.0004 AUC behind: the pre-registered
  "within 0.02 AUC" holds by a wide margin. Read with A2 (the VNBench signal is the splice): a 3B's state finds the splice
  as well as the 7B's; whether it finds RELEVANCE as well is the MMReD / HERBench question that F9's 7B sweeps set up (a 3B
  capture on MMReD is the natural next cell). Cost: the 3B scan is ~2.5x cheaper per block.
- [00:00] F11 queued (182138): the 3B's 36-layer capture on MMReD seq_len_8 train (where the blind control is at chance), so Q2
  is answered on relevance rather than on the splice; its fit pairs with F9's 7B MMReD sweep.
  B1 LOTO (`layers36_loto_N16.json`): the 3B transfers across the nine VNBench needle kinds at acc 0.97-0.98 / AUC up to
  0.993 (L26 0.977 / 0.993, L36 0.979 / 0.992) at almost every layer, i.e. at the 7B's best transfer layer (L12 0.972 / 0.988)
  and well above the 7B's deployed layer (L20 0.934 / 0.974); weakest unseen tasks cnt_edit2 0.971, ret_insert2 0.984.
  B1 verdict on VNBench: a 3B state is as good a splice detector as the 7B state and a better cross-needle-kind transfer;
  the size question on relevance is F11 (MMReD).
- **F6 DONE (182077, 44 min; `s2_gate/segments/siglip/*_siglip.md`):** the same change-point rule on SigLIP-B frame embeddings
  (vision side, question-blind). VNBench planted N=64, z=1: boundary recall 0.922, evidence purity 0.915, M/N 0.32 — a
  question-blind image embedding isolates the needles nearly as well as the question-conditioned L20 slot (0.983 / 0.979):
  the splice is visible, as A2 said. HERBench dense N=256 trailers: 0.43 / 0.48-0.53 (LM slot 0.32 / 0.44-0.52, pool 0.13):
  better, still far from the human shot intervals. HERBench N=64 all tasks: pooled purity 0.83 is an artefact of the long
  interval labels (AG* / MEGL / MPDR / RLPC: a person visible for most of the clip); on the shot and action tasks purity is
  0.08-0.13 (TSO 0.13, SVA 0.10, AC 0.08, FAM 0.13, FOM 0.11). Verdict for the unit: content-defined events isolate spliced
  needles (any feature) and do not recover human evidence intervals in real footage (any feature, any grid tried); the 1 s
  merge can be replaced by a vision-side change-point rule on VNBench, and that is the only place it is known to work.
- **F3a DONE (182067, 21 min; `herbench/qwen2.5-vl-7b/s4_method/native_mp1003520/planted_N64/twopass_oracle/20261014_235622_*`):**
  the FIRST two-pass read on HERBench (oracle gate, planted N=64, 1 MP, 532 pinned rows with evidence): **0.630 [0.588, 0.669]**
  = the evidence-only unfenced read of the UNIT table (E frame@hi 0.633) to the third decimal, per task too (AC 0.70 / 0.68,
  TSO 0.74 / 0.74, FOM 0.72 / 0.74, FAM 0.76 / 0.78, ASII 0.84 / 0.84, AGBI 0.96 / 0.96, AGLT 0.82 / 0.82, SVA 0.30 / 0.30,
  MEGL 0.18 / 0.18, MPDR 0.22 / 0.24): as on VNBench, the packed read behind an oracle gate is the evidence-only read at
  any N. Against the old 512 px plain planted N=64 row: TSO 0.24 -> 0.74, AC 0.51 -> 0.70, FAM 0.58 -> 0.76, FOM 0.60 -> 0.72
  (the 1 MP plain baseline F3f is queued for the fair number). What the gate must reach is this 0.630; F3b (union gate) tells.
- **F9 MINERVA blind control DONE (182112 capture 45 min, fit 182139 `minerva/.../s2_fit/planted_N16_qlast_5fold.json`):**
  fenced question-LAST on MINERVA: AUC 0.52-0.53 at L12 / L20 / L24 (chance) vs 0.64 question-first. So the weak MINERVA
  probe IS question-conditioned; the signal is real and small. With MMReD (0.49) and HERBench (0.53-0.57) this makes
  VNBench the only dataset where the blind control is not at chance: three natural-evidence datasets carry the relevance
  claim, one spliced dataset carries the N-invariance read.
- **C1c DONE (182089, 55 min; `.../planted_N64/twopass_extend-min1_foldA/`, table `s4_method/EXTEND_C1c_min1.md`):** rank-and-
  extend from ONE block (patience 2, cap 16): **0.799 vs 0.878** (C1 from four blocks: 0.844). The failure flips from over-
  reading to under-reading: 371 / 673 rows stop after three reads with three blocks; ordering rows stop before their four
  needles are in (ord_edit1 / ord_insert1 11 / 75 wrong, every one with a needle missing from the final set), counting rows
  miss needles too (cnt_edit1 8, cnt_insert1 8 of the wrong rows) while the leak count halves (1.4 false frames vs 3.4).
  Retrieval again untouched (1.00 / 1.00 / 0.96). Reading: the answer-stability rule is not an estimator of k — a wrong answer
  is as stable as a right one (three needles of four give the same wrong ordering three times in a row), and extension past
  k inflates counts; the two starts bracket the thresholded read from both sides without reaching it. C1d (patience 3) is
  the last variant; the threshold-free read is closed as a method for ordering and counting unless a stop signal other than
  answer stability is found (e.g. the gate's own score gap, which is a threshold again).
- **F8 DONE (182101, 48 min, n307; `.../planted_N64/twopass_qlastgate_foldA/20261014_233833_*`):** the two-pass read behind the
  QUESTION-BLIND L20 gate (fenced_qlast scan, gate fitted on haystacks B at N=16) on the 673 fold-A rows at N=64: **0.847
  [0.822, 0.872] vs 0.878 question-first** (same rows, same read). The blind gate misses nothing (fn 0.02 vs 0.01) but keeps
  6.84 blocks for 2.9 needles (false 3.96 / question, exact set 0.685 vs 0.75 / 0.911): its specificity 0.95 at N=16 becomes
  four leaks at N=64. The read pays where leaks count: cnt_edit1 0.90 vs 0.99, cnt_insert1 0.80 vs 0.89, ord_insert2 0.89 vs
  0.97; retrieval identical. Reading (with A2): the splice is visible without the question (AUC 0.997 either way), and what
  the question buys is the specificity that makes the kept set small enough to read — 0.95 -> 0.989 per frame, 4 -> 0.75
  false frames at N=64, 3 points of accuracy, more at larger N where leaks scale with N. So the pipeline DOES separate the
  two gates on VNBench, by precision rather than by detection; the honest sentence is "the needle is found without the
  question; the question is needed to reject the haystack".
- **C1d DONE (182090, 64 min; `.../twopass_extend-min1-p3_foldA/`, table `s4_method/EXTEND_C1d_min1_p3.md`):** start from one
  block with patience 3: **0.838 vs 0.878** — between C1 (0.844, start 4) and C1c (0.799, start 1 / patience 2). Ordering is
  recovered (1.00 / 0.96 / 0.89, missed 0.00-0.04) at the price of counting again (cnt_edit1 0.78, cnt_insert1 0.71; 3.5
  false frames per question; final sets 4-16 blocks, 5.5 reads per row). The {start, patience} family tops out 3.4-4 points
  below the thresholded read with the loss always on counting; the C1 line is closed. Cost note: 3-5.5 reads per row made
  these runs 50-65 min against 20 min for the thresholded two-pass on the same rows.
- **F7a DONE (182084, 24 min for 1,344 rows = 1 s / row; `vnbench/qwen2.5-vl-32b/s4_method/native_mp151200/planted_N64/
  twopass_read7b_folds/20261015_003026_*`):** Qwen2.5-VL-32B (4-bit, mp151200) reads EXACTLY the frames the 7B's fitted gate
  kept (folds A+B, planted N=64, kept 3.52 blocks, false 0.64 / question): **0.903 [0.886, 0.919] vs the 7B's 0.866 behind
  the same kept sets (+3.7)**. Per task 32B / 7B: cnt_edit1 1.000 / 0.965, cnt_insert1 0.940 / 0.793, cnt_edit2 0.340 /
  0.200, ord_edit1 1.000 / 0.993, ord_insert1 0.987 / 0.987, ord_insert2 0.940 / 0.967, ret_edit1 1.000 / 1.000,
  ret_insert1 1.000 / 0.987, ret_insert2 0.927 / 0.907. The pre-registered predictions (cnt_insert1 -> ~0.95, cnt_edit2 ->
  ~0.34, pooled -> ~0.91) all land. The reader swap is modular and cheap: the 7B scans once, the 32B reads 3.5 frames per
  question, so the 32B row costs 1.1x the 7B two-pass, not 5x. F7b (32B behind the oracle sets) is queued for the ceiling;
  the official-grid circular row with this reader (N=64 / 256, four tries) is the next headline cell (~2 + 6 h at 1 s / row).
- [00:58] F7c / F7d queued (182593 / 182594, 4d_1g, ~1.5 h each at 1 s / row): the 32B re-reads the 7B's official-grid kept
  sets with all four option orders (N=64; N=256 merged), scored circular against the 7B's 0.677 / 0.821 — the headline
  official number with the reader swap, at the cost of a read only.
- **F3g DONE (182073, 65 min; `minerva/qwen2.5-vl-7b/s1_eval/native_mp1003520/planted_N64/plain/20261015_002120_*`):** the plain
  read of MINERVA planted N=64 at 1 MP on the pinned rows with evidence: **0.321 [0.278, 0.364]** (489 rows; letter prior
  0.21; question-only T 0.19; evidence-only best unit 0.42). Per type: situational 0.60, reading 0.44, state_changes 0.40,
  cause 0.37, temporal 0.36, object 0.34, numerical 0.30, goal 0.29, event 0.28, spatial 0.22, counting 0.20, counterfactual
  0.13. This is the baseline the oracle (F3c, queued) and union-gate (F3d, running) two-pass rows are read against.
- **F9 MMReD seq8 DONE (182109 capture 25 min; fit 182127 105 min; `outputs/diag/fits/layers28_seq8_train_5fold.json`):** the
  RELEVANCE layer sweep — official MMReD seq_len_8 train, 24 question types, 9,600 frames, blind control at chance, every
  decoder layer, 5-fold by qid: acc / AUC rise monotonically from L1 0.738 / 0.826 through L8 0.829 / 0.925, L12 0.869 /
  0.951, L16 0.918 / 0.978, L18 0.948 / 0.990 to a **peak at L20: 0.968 / 0.9961** (L19 0.965, L21 0.968), then decline:
  L24 0.958 / 0.994, L28 0.956 / 0.9925. The partly-global family ("where was A when B first appeared") peaks at L20 as well
  (char_on_char_first_app 0.94, room_on_char_first_app 0.985, n_room 0.978) and falls by 0.02-0.04 at L24-28. So the
  deployed layer is the measured optimum of the question-conditioned signal, not a legacy choice: relevance is assembled
  through the middle of the stack and written into the slot by layer 19-20, and the last eight layers lose a little of it
  (the VNBench splice signal, by contrast, is flat to L28). Early exit at L20 saves the remaining 8 of 28 layers (29 %).
- **F3d DONE (182070, 76 min; `minerva/qwen2.5-vl-7b/s4_method/native_mp1003520/planted_N64/twopass_union/20261015_002536_*`):**
  the two-pass read on MINERVA planted N=64 behind the UNION gate (VNBench + HERBench + MMReD labels, no MINERVA labels):
  **0.274 [0.233, 0.315] vs the plain read 0.321** — the gate HURTS on the dataset it was not fitted on. Gate accounting: kept
  6.74 blocks per question with 6.16 false and 2.37 missed of 2.95 evidence frames (exact set 0.014; recall ~0.2), so the
  read loses most of the evidence the plain read still had in view and gains fillers. This is the pipeline form of the D1
  leave-one-dataset-out row (VNBench->MINERVA probe AUC 0.63): a probe whose labels do not cover a dataset is worse than no
  gate there. The MINERVA oracle two-pass (F3c, pending) gives the ceiling the right labels would reach.
- **F3e DONE (182071, 91 min; `vnbench/qwen2.5-vl-7b/s4_method/native_mp151200/planted_N64/twopass_union/20261015_002739_*`):**
  VNBench planted N=64, all 1,344 rows, two-pass behind the UNION gate: **0.876 [0.859, 0.894] vs 0.866 for the two fold
  gates** (per task within noise: cnt_edit1 0.993 / 0.965, cnt_insert1 0.793 / 0.793, ord_insert2 0.993 / 0.967, ret_insert2
  0.940 / 0.907); gate accounting 0.17 false and 0.00 missed per question, exact set 0.920 (fold gates 0.64 / 0.01 / 0.908).
  CAVEAT: the union gate was fitted on every VNBench N=16 haystack, and the N=64 rows reuse those haystacks (the footage leak
  the fold split exists to prevent), so its cleaner kept sets are partly in-sample; the fair reading is "one gate trained
  on three datasets costs VNBench nothing", not "+1 point". The three-benchmark gate row is therefore: VNBench 0.876 (no
  loss), HERBench F3b (running), MINERVA 0.274 vs plain 0.321 (no labels -> harmful).
- **F9 MMReD seq16 DONE (182110 capture 34 min; fit 182136 129 min; `outputs/diag/fits/layers28_seq16_train_5fold.json`):**
  the seq_len_16 sweep replicates seq8 layer for layer: L1 0.792 / 0.867 -> L12 0.889 / 0.959 -> L18 0.952 / 0.992 -> **L20
  0.974 / 0.9970 (peak)** -> L24 0.967 / 0.996 -> L28 0.962 / 0.9946. Two splits, one curve: the relevance optimum is layer
  20 of 28 on MMReD. HERBench's 28-layer capture (182111) is at 800 / ~1,030 rows (full native resolution, 2,500 tok /
  frame, ~3.5 h); the HERBench plain baseline 182072 runs at 27 s / row against a 4 h limit and may time out before it
  writes, so an 8 h copy (186024) was queued as insurance (cancel whichever is redundant).
- **F7d DONE (182594, 81 min for 5,400 rows; `vnbench4/qwen2.5-vl-32b/s4_method/native_mp151200/uniform_N256/
  twopass_merged_read7b_folds/20261015_005613_*`, `circular.md`):** the 32B reads the 7B gate's MERGED kept sets of the
  official N=256 grid under all four option orders. **Circular overall 0.841 (7B 0.821; published 7B-class 0.338)**: retrieval
  0.967 (7B 0.960), ordering 0.949 (0.951), counting 0.609 (0.553); per task cnt_edit1 0.953 (0.873), cnt_insert1 0.800
  (0.687), cnt_edit2 0.073 (0.100; try-0 0.333 — the 32B counts objects better once but not four times the same way),
  ord_edit1 1.000, ord_insert1 0.980, ord_insert2 0.867 (0.920), ret 1.000 / 1.000 / 0.900. Try-0 0.892 vs circular 0.841:
  the option-order loss is now 5 points, larger than the reader gap, and is the next lever (permutation-averaged letter
  readout). Eight tasks without cnt_edit2, circular: 0.938 (7B 0.912). F7c (N=64) finishing.
- **Order-sensitivity analysis (CPU, `outputs/_scratch/gate_sprint_1014/circular_vote.py`; tables `vnbench4/qwen2.5-vl-7b/
  s4_method/CIRCULAR_VOTE_{N64,N256_merged}.md`, 32B run dir `circular_vote.md`):** map each try's letter to its option text
  and take the majority over the four orders. Circular -> vote -> try-0: 32B N=256 merged **0.841 -> 0.887 -> 0.892**
  (counting 0.609 -> 0.696, ordering 0.949 -> 0.987, retrieval 0.967 -> 0.978); 7B N=256 merged 0.821 -> 0.858 -> 0.861;
  7B N=64 0.677 -> 0.730 -> 0.737. The vote recovers the circular loss almost entirely (to within 0.5 pt of try-0), so
  4-5 points of the official score are option-order sensitivity of the reader, not evidence selection. This is an
  analysis (the vote is outside the model); the in-model form is a letter readout averaged over the option orders, which
  is one forward per order at ~1 s each on the kept frames — a readout cell, not a gate cell.
- **F7c DONE (182593, 99 min for 5,400 rows; `vnbench4/qwen2.5-vl-32b/.../uniform_N64/twopass_read7b_folds/20261015_005612_*`):**
  the 32B on the 7B gate's official-grid kept sets at N=64 (no merge, coverage 0.95): **circular 0.695 (7B 0.677)**, try-0
  0.779 (7B 0.737), vote 0.767; retrieval 0.853, ordering 0.760, counting 0.471 (7B 0.849 / 0.744 / 0.438). With F7d: the
  reader swap adds +1.8 at N=64 and +2.0 at N=256 circular, +4 and +3 at try-0; the N=64 number is bounded by needles out
  of the grid's view, the N=256 one by order sensitivity and cnt_edit2.
- **F3c DONE (182069, 11 min; `minerva/qwen2.5-vl-7b/s4_method/native_mp1003520/planted_N64/twopass_oracle/20261015_001052_*`):**
  MINERVA planted N=64, two-pass behind the ORACLE gate: **0.364 [0.323, 0.407]** = the evidence-only read (E frame@hi 0.362)
  again; vs plain 0.321 (+4.3) and vs the union gate 0.274. Per type oracle / plain: reading 0.62 / 0.44, object 0.46 /
  0.34, counting 0.32 / 0.20, cause 0.35 / 0.37, temporal 0.28 / 0.36, counterfactual 0.19 / 0.13, situational 0.50 / 0.60.
  The MINERVA row of the three-benchmark table: plain 0.321 < oracle 0.364 is the whole room a gate has there (the labels
  are a lower bound and the frames are hard), and a gate that has not seen MINERVA labels (0.274) spends it twice over.
- **F7b DONE (182085, 22 min; `vnbench/qwen2.5-vl-32b/s4_method/native_mp151200/planted_N64/twopass_read7b_oracle/
  20261014_232738_*`):** the 32B behind the ORACLE kept sets at planted N=64: **0.910 [0.894, 0.925]** vs 0.903 behind the
  fitted gate (F7a): the gate costs the 32B 0.7 pt (the 7B: 0.877 oracle vs 0.866 fitted, 1.1 pt). Per task oracle:
  cnt_edit1 1.000, cnt_insert1 0.953, cnt_edit2 0.333, ord 1.000 / 0.987 / 0.980, ret 1.000 / 1.000 / 0.940. The 32B
  two-pass ceiling on VNBench planted is 0.91, and the fitted gate reaches it within a point.
- [03:25] F9 HERBench 28-layer capture 182111 TIMED OUT at 4:00:18 (full native resolution, ~2,500 tokens per frame, 12 s per
  row; gate_capture writes capture.npz only at the end, so the 4 GPU-h are lost). Resubmitted as F9b (189689): 1 MP
  (mp1003520, the HERBench operating point), 100 rows per task, 6 h limit (~1-1.5 h expected).
- [04:20] F3f HERBench 1 MP plain baseline 182072 TIMED OUT at 4:00:29 at row ~500 / 532 (27 s per row; evaluate.py writes
  eval.csv at the end, so nothing was kept; 4 GPU-h). The 8 h insurance copy 186024 is at 250 / 532 and is the F3f row.
  Running accuracy at matched row counts (the pinned rows run in the same task order): plain 0.574 at 500 rows (182072),
  union gate 0.546 at 500 rows (182068) — the HERBench union gate is slightly below plain, read against the oracle's 0.630;
  per-task table when both land. F11 3B MMReD fit (187418) at L24 of 36: acc 0.846 / AUC 0.933 and still rising
  (L20 0.816 / 0.916), against the 7B's 0.968 / 0.996 at L20 on the SAME 1,200 rows / 9,600 frames / 0.491 positive rate
  (both captures fenced_qfirst, 512 px native, limit 50 per type). The relevance probe scales with model size where the
  VNBench splice probe did not (3B 0.987 vs 7B 0.991); verdict after the remaining 12 layers.
- **F3b DONE (182068, 4 h 06 min for 532 rows; `herbench/qwen2.5-vl-7b/s4_method/native_mp1003520/planted_N64/twopass_union/
  20261015_002536_*`; table `herbench/qwen2.5-vl-7b/s4_method/HERBENCH_ROWS_N64.md`, script `_scratch/gate_sprint_1014/
  herbench_rows.py`):** HERBench planted N=64 at 1 MP, two-pass behind the UNION gate (no HERBench-specific threshold):
  **0.513 [0.470, 0.555]** vs the oracle two-pass 0.630 and the plain read 0.574 at the same first 500 rows (182072, timed
  out; the full plain row is 186024). Gate accounting: kept 5.91 blocks, 4.83 false, 1.77 missed of 2.85 evidence frames,
  exact set 0.024, every evidence frame kept on 23.7 percent of rows. The failure is calibration per task, in both
  directions: AC recall 0.01 (96 percent of its rows keep ZERO blocks; the read is question-only and lands at 0.06 =
  the text-only T row 0.04), MEGL 0.02, MPDR 0.10, FAM 0.13, FOM 0.20 (46 / 64 / 44 / 24 percent of rows with nothing
  kept), while AGAR keeps 15.8 blocks (recall 0.41 / spec 0.76), and only TSO and SVA — the two tasks the transfer fits
  ranked at AUC 0.87 — have a usable operating point (recall 0.92 / spec 0.92; 0.89 / 0.89). Per task union / oracle /
  T: TSO 0.62 / 0.74 / 0.14, FAM 0.50 / 0.76 / 0.44, FOM 0.48 / 0.72 / 0.30, AC 0.06 / 0.70 / 0.04, ASII 0.76 / 0.84 /
  0.68, AGBI 0.90 / 0.96 / 0.84, SVA 0.32 / 0.30 / 0.30, MEGL 0.20 / 0.18 / 0.16, MPDR 0.32 / 0.22 / 0.28. The loss is
  recall, not leaks: rows whose kept set covers all evidence read 0.683 vs the oracle's 0.698 on the same rows with 10
  false frames per question; rows with a missed frame read 0.461 vs 0.608. Three-benchmark gate row, complete: VNBench
  0.876 (no loss; splice), MMReD per-frame 0.962 / 0.969 (read behind it unchanged from the campaigns), HERBench 0.513
  vs plain ~0.57 vs oracle 0.630 (harmful), MINERVA 0.274 vs plain 0.321 vs oracle 0.364 (harmful). The sentence: the
  pointwise L20 probe gates what it can detect per frame (splices, MMReD characters, HERBench shot order); on action,
  counting and egocentric tasks its recall at any one threshold is 0.01-0.20 and a read behind it is a question-only
  read. The D1 union table predicted this (HERBench 0.54 / 0.85 at N=16): the fix is not a better threshold but a
  better per-frame signal on real footage, which is what the 1 MP layer sweep F9b (running) and a HERBench-trained gate
  at that resolution would test.
- [05:00] F12 queued (CPU, 4h_0g; `_scratch/gate_sprint_1014/f12_3b_head.sbatch`): the 3B's MMReD sweep (F11, 187418) peaks at
  L27 0.869 / 0.947 against the 7B's 0.968 / 0.996 on the same frames. Reason: before reading the 10-point gap as model
  size, rule out the head (D2 showed MLP / concat gain <= 0.3 pt on the 7B): MLP at L27 and L20, logistic and MLP
  concat 20+27+32, same 5-fold by group.
- **F11 DONE (capture 182138 at 00:02, 36 layers; fit 187418, 141 min; `outputs/diag/fits/layers36_3b_seq8_train_5fold.json`):**
  Qwen2.5-VL-3B on official MMReD seq_len_8 train, the SAME 1,200 rows / 9,600 frames / 0.491 positive rate / fenced_qfirst
  layout as the 7B's F9 sweep, 5-fold by group. **Peak L27 acc 0.869 / AUC 0.947 / recall@spec95 0.726 vs the 7B's L20
  0.968 / 0.996 / 0.981.** Curve: L1 0.743 / 0.828 -> L12 0.795 / 0.891 -> L20 0.816 / 0.916 -> L27 0.869 / 0.947 (peak,
  75 percent depth as the 7B's L20 is 71 percent) -> L32 0.862 / 0.945 -> L36 0.840 / 0.929 (the same late decline). Per
  type at the peaks, 7B minus 3B AUC: ~0 on the index-named types (room / char / n_char / char_on_char AT_FRAME 1.000 both;
  first_app 0.999 / 0.982; n_empty 1.0), 0.09-0.12 on first_at_room, last_at_room, final_app, crowd_count, crowded_room,
  who_spend, and **0.19-0.24 on the compositional types** (room_on_char_final_app 0.988 / 0.749, n_room_on_char_final_app
  0.986 / 0.776, char_on_char_first_app 0.940 / 0.736, steps_in_room 0.999 / 0.787). Reading with B1 (VNBench: 3B 0.9987
  vs 7B 0.999, splice) and A2: the per-frame signal the gate reads is three things, and they scale differently — a splice
  or a frame named in the question is in a 3B's state as in a 7B's; "is this the frame where A was when B first
  appeared" (relevance that composes two entities inside the block) is in the 7B's layer-20 state at AUC 0.98 and in the
  3B's best layer at 0.75-0.80. Q2's answer: the gate needs the 7B as its feature extractor for the relevance tasks, not
  for the needle tasks. F12 (194082) tests whether an MLP / multi-layer head closes any of the 3B gap.
- **F12 DONE (194082, 19 min CPU; `outputs/diag/fits/head_3b_seq8_{mlp_L27,mlp_L20,concat,concat_mlp}_5fold.json`):** the 3B's
  MMReD gap is not the head. Same capture and folds: logistic L27 0.869 / 0.947 -> **MLP L27 0.884 / 0.962** (recall@spec95
  0.726 -> 0.772); MLP L20 0.876 / 0.958; concat 20+27+32 logistic 0.865 / 0.949, MLP 0.881 / 0.962. The best head closes 1.5
  of the 10 points of accuracy and 0.015 of the 0.049 AUC to the 7B's logistic L20 (0.968 / 0.996); the 7B's own MLP gain
  was 0.2 pt (D2). The rest is the state: a 3B does not carry the compositional relevance a 7B does at any layer or head
  we fit. F9b capture (189689) DONE at 05:20: 1,018 rows / 16,288 frames, 28 layers, 1 MP, 1 h 57 min; fit queued below.
- [05:30] F9b fit queued (195190, CPU 4h_0g, 16G; the seq16 28-layer fit peaked at 11 GB RSS, this capture is 16,288 frames):
  per-layer logistic, 5-fold by video, plus one classifier per task -> `s2_fit/layers28_isolated_N16_mp1003520_5fold.json`.
  Decides (a) whether HERBench relevance peaks at L20 as MMReD does, (b) whether 1 MP lifts the HERBench probe above the
  native-resolution 0.806 / 0.774 at L20 (the F3b calibration failure is a recall failure on AC / FAM / FOM / MEGL / MPDR), and
  therefore (c) whether a HERBench-trained 1 MP gate is worth a two-pass read (the next GPU cell, if the per-task AUC on the
  action tasks clears ~0.85; otherwise the HERBench row stands as "oracle 0.630, pointwise gate harmful").
- **F3f DONE (186024, 4 h 40 min; `herbench/qwen2.5-vl-7b/s1_eval/native_mp1003520/planted_N64/plain/20261015_020726_*`):** the
  plain read at the two-pass rows and resolution (HERBench planted N=64, 1 MP, 64 frames dense, 76k tokens): **0.558 [0.517,
  0.600]**. The HERBench row is complete — plain 0.558 / union gate 0.513 / oracle two-pass 0.630 (table `s4_method/
  HERBENCH_ROWS_N64.md`). Per task plain / union / oracle: TSO **0.38 / 0.62 / 0.74** (the one task where the gate has an
  operating point gains 24 points over plain, 12 short of the oracle), AC 0.30 / 0.06 / 0.70 (gate keeps nothing), FAM
  0.64 / 0.50 / 0.76, FOM 0.70 / 0.48 / 0.72, ASII 0.76 / 0.76 / 0.84, AGAR 0.94 / 0.75 / 0.72 (text-answerable; the
  dense read beats even the oracle's single evidence frame), AGBI 0.94 / 0.90 / 0.96, AGLT 0.84 / 0.82 / 0.82, SVA 0.30 /
  0.32 / 0.30, MEGL 0.20 / 0.20 / 0.18, MPDR 0.28 / 0.32 / 0.22. On rows whose kept set covers the evidence: plain 0.619,
  union 0.683, oracle 0.698; on rows with a miss: 0.539 / 0.461 / 0.608. So the gate is worth +6 over plain where it
  recalls the evidence and -8 where it does not, net -4.5; the oracle is +7 over plain. Dense plain cost: 76k tokens per
  row (31 s) vs the two-pass's 64 block forwards of 1.2k plus a 7k read (27 s): no saving at 1 MP either, since the
  per-frame token count (1,224) makes the scan the cost.

## [2026-10-15 07:15] GATE SPRINT — closing entry (brief `GATE_SPRINT_24H_2026-10-14.md`; results `docs/gate_design_2026-10-14/sprint_results.md`; brief addendum in `docs/GATE_DESIGN_2026-10-14.md`)

Cost: 33 GPU jobs / 36 GPU-h (8 lost to two 4 h timeouts at full native resolution on HERBench), 22 CPU jobs. One line per
cell: job id, what it decided, prediction met or not. Every VNBench per-frame number below is splice detection (A2).

- A1 181990 + E1 182041: VNBench 28-layer sweep — AUC 0.99 at layer 1, 0.999 from 13, acc flat 0.991-0.992 from L17 to L28. Predicted a late decline: NOT met (splice signal).
- A2 181991 + 182042: question-blind probe on VNBench — AUC 0.997 (predicted < 0.65). KILL RULE FIRED; blind LOTO 0.982 > question-first LOTO 0.934.
- F8 182100 / 182101: blind L20 gate in the two-pass, fold A N=64 — 0.847 vs 0.878 (misses 0.02, leaks 3.96 per question). The question buys specificity.
- A3 182003 + 182043 + 182112 / 182139: MINERVA pointwise probe AUC 0.64 (blind 0.52-0.53); relational row unmeasurable with regex labels. Predicted >= 0.75 on reading / object types: NOT met (0.67).
- B1 182008 + 182044: Qwen2.5-VL-3B on VNBench — peak L27 0.987 / 0.9987 vs 7B 0.991 / 0.999; LOTO 0.98. Predicted within 0.02 AUC: met (splice).
- F11 182138 + 187418, F12 194082: the 3B on MMReD relevance — 0.869 / 0.947 vs the 7B's 0.968 / 0.996 on the same frames; heads recover 1.5 pt; gap on compositional types 0.19-0.24 AUC. The size row splits: proxy for needles, 7B for relevance.
- C1 182005, C1b 182009, C1c 182089, C1d 182090, F10 182063 / 182133: threshold-free reads 0.844 / 0.814 / 0.799 / 0.838 vs 0.878; in-scan judge ranks at AUC 0.960 vs 0.999. Predicted within 1 pt of the threshold: NOT met. Closed.
- D1 181995 / 181996: union probe (45 types) reproduces every dataset's cut within 1-2 pt; LODO breaks the cut, keeps the ranking. Predicted: met.
- D2 181997 / 181998: MLP + 0.2 in domain, + 1-2.5 LOTO; concat no better. Predicted "head not the limit": met.
- D3 (CPU, LEAK_CURVE.md): false frames linear in N (0.05 -> 0.99 at N=8..128), exact rows read 0.886-0.897 at every N. Predicted: met.
- D4 182001, F5 182062, F6 182077: change-point units — VNBench purity 0.98 (slot) / 0.915 (SigLIP); HERBench 0.08-0.17 on shot / action tasks at every grid. Predicted "units recover intervals on dense grids": NOT met. Closed.
- F9 182109 / 182127, 182110 / 182136: MMReD relevance layer sweep — peak L20 (0.968 / 0.996; seq16 0.974 / 0.997), decline to L28. Predicted a mid-stack peak: met; L20 is the measured optimum.
- F9 182111 TIMEOUT (full res); F9b 189689 + fit 195190: HERBench relevance sweep at 1 MP — L20 0.782 / 0.765, plateau L21-28 at 0.79 / 0.78 (no L20 peak, no decline); resolution changes nothing (native L20 0.806 / 0.774); action tasks AUC 0.72-0.76 at every layer, TSO / SVA 0.93 / 0.88. Predicted "1 MP lifts the action tasks": NOT met; no gate cell follows.
- F13 199251: reader-derived labels (judge rank x answer cardinality) -> probe 0.926 / 0.980 vs 0.991 / 0.999 on construction labels (0.964 / 0.987 without cnt_edit2). Band >= 0.98 / 0.995: NOT met; the supervised threshold is worth 2.7-6.5 pt per frame.
- F3a 182067 / F3c 182069: oracle two-pass = evidence-only read on HERBench (0.630 vs 0.633) and MINERVA (0.364 vs 0.362). Predicted: met. The read is solved; the gate is the problem on real footage.
- F3b 182068 / F3f 186024 (182072 TIMEOUT): HERBench plain 0.558 / union gate 0.513 / oracle 0.630; TSO 0.38 -> 0.62 -> 0.74, AC 0.30 -> 0.06 -> 0.70. Predicted "gate between plain and oracle": NOT met pooled (recall failure on action tasks), met on TSO.
- F3d 182070 / F3g 182073: MINERVA plain 0.321 / union gate 0.274 / oracle 0.364. Harmful without labels, as D1's LODO row predicts.
- F3e 182071: VNBench union gate 0.876 vs fold gates 0.866 (footage-leak caveat): no loss. Predicted: met.
- F7 182083 smoke, F7a 182084, F7b 182085, F7c 182593, F7d 182594 (+ circular_vote.py): the 32B reads the 7B's kept sets — planted 0.903 (oracle sets 0.910; 7B 0.866), official circular N=64 0.695 / N=256 merged 0.841 (7B 0.677 / 0.821); vote over 4 orders 0.887 (try-0 0.892). Predicted 0.91 / 0.95 / 0.34 per task: met (0.903 / 0.940 / 0.340).

Code (uncommitted, for Tal's review): `experiments/gate_fit.py` (--model, --concat-layers, --save-gate flow unchanged), `experiments/evaluate.py`
(--two-pass-extend family, --kept-from), `core/backbones` (QWEN2_5_VL_3B + registry + test; 16 tests green), scratch
`outputs/_scratch/gate_sprint_1014/` (leak_curve, segment_stats, extend_compare, fit_table, siglip_embed, circular_vote, herbench_rows, sbatch files).
Downloads: Qwen2.5-VL-3B-Instruct, google/siglip-base-patch16-224 (HF cache). Nothing logged to RESULTS.md; no commits; no artifact edits.
Open after the sprint: the week-3 list in the brief addendum (gate on multi-frame units for real footage, permutation-averaged
readout = Tal's call, enumeration counting, Gemma / InternVL rows, the 1 fps leaderboard row). Nothing is running at 08:10.
- [07:40] F13 queued (199251, CPU 4h_0g; `_scratch/gate_sprint_1014/derived_labels.py`): the brief's open week-1 row — labels from the
  model's own in-scan yes/no rank binarised by the ANSWER's cardinality (ret 1, ord 4, cnt = the gold number) on the F10
  judge capture (planted N=16, 1,350 questions), probe fitted on them and tested against construction labels, 2-fold by
  haystack, beside the construction-label fit. Reason: it is the one Q1 ablation row the design table names that no job
  has run; on VNBench it is a robustness check (the answer fixes k), as the brief states.
- **F13 DONE (199251, 81 s CPU; `vnbench/qwen2.5-vl-7b/s2_gate/fits/DERIVED_LABELS_L20_L12.md`):** reader-derived labels on the F10
  judge capture (planted N=16, 1,350 questions, 2-fold by haystack). The answer's cardinality IS the evidence count on 8 of 9
  tasks (ret 1, ord 4, cnt_edit1 / cnt_insert1 = the number) and never on cnt_edit2 (0.007: it counts objects inside the
  inserted picture, so the rule is undefined there). Derived set == true set: ret 1.00 / 1.00 / 0.91, cnt 0.89 / 0.91,
  ord 0.77 / 0.89 / 0.62 (pooled 0.78; 0.87 without cnt_edit2) — the ordering tasks need four of sixteen ranked right.
  Probe fitted on the derived labels, tested against construction labels, L20: **pooled 0.926 / AUC 0.980 / recall 0.95 /
  spec 0.92 vs 0.991 / 0.999 / 0.995 / 0.990 on construction labels**; without cnt_edit2 0.964 / 0.987. Per task the
  deficit sits where the judge ranks worst (ord_insert2 0.897 vs 0.972, cnt_edit2 spec 0.50 because the rule labels
  3-5 blocks where one is true). L12: 0.916 / 0.972 vs 0.971 / 0.999. Band in the brief (>= 0.98 / 0.995): NOT met. Row
  for the paper: "the model's own verdicts plus the answer's cardinality train a probe that ranks at AUC 0.98 and holds a
  threshold 2.7-6.5 points worse per frame than construction labels; the supervised threshold is worth that much." Splice
  caveat applies (VNBench).
- **F9b DONE (capture 189689, 1 h 57 min; fit 195190, 2 h 18 min CPU; `herbench/qwen2.5-vl-7b/s2_fit/layers28_isolated_N16_mp1003520_
  5fold.json`):** HERBench isolated N=16 at 1 MP, 1,018 rows / 16,288 frames (positive rate 0.186), all 28 layers, 5-fold by
  video. Pooled acc / AUC: L1 0.685 / 0.555 -> L12 0.717 / 0.659 -> L16 0.764 / 0.732 -> **L20 0.782 / 0.765** -> L21 0.792 /
  0.779 -> plateau to L28 (0.794 / 0.780; best L25 0.793 / 0.781). No L20 peak and no late decline here: the HERBench
  signal keeps rising to layer 21 and stays flat, unlike MMReD's rise-and-fall around L20 and VNBench's layer-1 saturation.
  Resolution changes nothing: native full-res L20 was 0.806 / 0.774 (TSO 0.93, SVA 0.90, AG* 0.54-0.65, MEGL / MPDR 0.56) and
  1 MP L20 is TSO 0.92, SVA 0.89, AG* 0.61-0.69, MEGL / MPDR 0.54-0.56. Per task at the best layer (L25): TSO 0.93 (recall
  0.76 / spec 0.93), SVA 0.88, **AC 0.76, FOM 0.76, FAM 0.73, ASII 0.74**, AGBI 0.70, AGLT 0.63, AGAR 0.55, MPDR 0.57, MEGL
  0.55. Decision (rule set at 05:30): the action tasks do not clear 0.85 at any layer or resolution, so a HERBench-trained
  gate would only re-create the TSO / SVA operating point the union gate already has; NO two-pass cell is submitted and
  the HERBench row stands as plain 0.558 / gate 0.513 / oracle 0.630. What the sweep says about the limit: a pointwise
  frame state carries HERBench shot-order and viewpoint evidence (0.9) and not action evidence (0.72-0.76), because an
  action is a multi-frame event and a 1 MP still of it is ambiguous; the next test on real footage is the gate on multi-
  frame units (3-5 frame clips as the block; the Aug-2 clip-block result moved the own-verdict AUROC 0.835 -> 0.85), not
  another layer, head or resolution of the per-frame probe.

## [2026-10-17 19:25] POST-SPRINT — MMReD two-pass ladder + evidence-vs-k by reader size (PRE-REGISTERED before any result)

Tal's go (2026-10-17): "go ahead with the mmred ladder and the 3B/32B evidence-versus-k ladders". Context: the peer page
"Four Walls" (claude.ai/artifact/37uRUoMs17tTrohHeKisLN) classifies 56 tasks; MMReD had no two-pass run, so its O / G
columns are empty, and the k-wall-vs-reader-size figure had only the 7B and the 32B (F7b).

- [19:09] 231585 `vn3b_read_oracle_N64` (a100, 2h_2g): Qwen2.5-VL-3B reads the 7B's ORACLE kept sets (planted N=64,
  mp151200, `--kept-from` the 7B twopass_oracle eval.csv; 1,344 rows) -> `vnbench/qwen2.5-vl-3b/s4_method/.../twopass_read7b_oracle`.
  Beside it: 7B twopass_oracle 0.877, 32B read of the same sets 0.910 (F7b). Table script: session scratchpad `evk_by_size/evk.py`.
- [19:09] 231586 smoke: FIRST two-pass on MMReD (oracle gate, seq_len_8 test, 2 rows x 24 types) -> `_scratch/mmred_twopass/`.
  **PASSED** (48 rows, 32/48; 326 tok/frame, 1.4 s/row): index-referenced types answer from their single evidence frame
  (char_at_frame / room_at_frame 2/2, "step t" resolves because only that frame is shown), whole-video types read all 8
  frames (spend_* / where_spend 0/2, rooms_visited 1/2 = the plain read), steps_in_room k=5 -> 1 (k-wall), crowd_count 0
  (perception). Rows whose evidence set is EMPTY are read with zero frames and answered from the question ("Nobody",
  143 tokens): the unit table's E drops those rows, so O vs E8 is compared on rows with n_evid > 0.
- [19:09] 231587 `mmred_gate_L20_seq16` (CPU 4h_0g): the deployable MMReD gate = L20 logistic on the seq_len_16 TRAIN capture
  (182110; 19,200 frames; the VNBench gate was also fitted on one N=16 capture; seq8+seq16 together would exceed the 16G
  CPU cap given the 11 GB the seq16 fit took) -> `mmred/qwen2.5-vl-7b/s2_gate/fits/gate_L20_seq16train.npz`.
- [19:20] 231593-231597 `mmred_tp_oracle_N{8,16,32,64,128}` (a100/l40s-public; 12h_4g x3, 24h_1g x2; 1.5-6 h limits): oracle
  two-pass on the full official test split at every N (1,200 rows each) -> `mmred/qwen2.5-vl-7b/s4_method/seq_len_N_test/twopass_oracle`.
  The gated ladder (`twopass_L20seq16`) follows the gate file and a gated smoke. Submit script + table: scratchpad
  `mmred_ladder/{submit_ladder.sh,ladder_table.py}`. Plain P(N) per type already exists (port faithful N=8 + diag grid
  N=16..128: 0.515 / 0.415 / 0.348 / 0.285 / 0.220), E8 / E16 from `s1u_unit/TABLE_seq{8,16}.csv`.

**Predictions, written before any ladder row exists:**
- P1 (oracle ladder = the knockout on MMReD): for each of the 19 fixed-k types, O(N) = E8 within binomial noise (+-0.07 at
  n=50) at every N in 16..128; pooled over the page's 12 N-wall types O stays flat at ~0.82 while P falls 0.59 -> 0.30.
  For the 5 whole-video types (room_empty, rooms_visited, spend_alone, spend_together, where_spend) the oracle keeps all N
  frames, so O(N) = P(N) within noise: the k-wall is untouched by selection, by construction.
- P2 (gated ladder): rows whose kept set equals the evidence read at O(N) (+-0.05). The gate's loss relative to O grows with N
  and splits by type: index-referenced types (*_at_frame, n_empty) lose through kept FALSE frames (the "step t" reference is
  lost once a second frame is shown; false frames ~ (1 - spec) x N), multi-frame types lose through MISSED frames. Pooled
  over the 12 N-wall types G(N) >= P(N) at every N (the MMReD gate is not harmful, unlike the HERBench / MINERVA union gate)
  and G(N) >= P(N) + 0.10 at N <= 64. Not predicted: G at N=128 on the index-referenced types; that cell is the test of
  whether a pointwise gate needs a precision rule on frame-indexed questions.
- P3 (E vs k by reader size, VNBench counting rows cnt_edit1 + cnt_insert1 behind the oracle sets, N=64): at k=1-2 the three
  sizes are within 0.05 of each other (retrieval, no k-wall); at k=5-6 the order is 3B < 7B (0.77 / 0.78) < 32B (0.96 / 1.00),
  and the 3B falls below 0.80 already at k=4. The N-wall slope by size is NOT tested by these runs (needs plain ladders at
  3B / 32B: ~4 h and ~18 h of GPU by the 7B's 6 h ladder; proposed, not yet approved).
- **231585 DONE (7 min; `vnbench/qwen2.5-vl-3b/s4_method/native_mp151200/planted_N64/twopass_read7b_oracle/20261017_191010_*`; table
  `outputs/scaleup/vnbench/EVK_BY_SIZE_N64.md`):** the 3B over the oracle sets **0.787** vs 7B 0.877 vs 32B 0.910 (same 1,344 rows).
  By k, all tasks, 3B / 7B / 32B: k=1 0.96 / 0.97 / 0.98; k=2 0.88 / 0.98 / 0.96; k=3 0.78 / 0.98 / 0.98; k=4 0.71 / 0.81 / 0.84;
  k=5 0.38 / 0.77 / 0.96; k=6 0.36 / 0.78 / 1.00. Counting (cnt_edit1 + cnt_insert1): k=4 0.59 / 0.94 / 1.00, k=5 0.38 / 0.77 / 0.96,
  k=6 0.36 / 0.78 / 1.00; cnt_insert1 k=5-6: 0.04 / 0.58-0.69 / 0.92-1.00. P3: k=5-6 order MET, "3B < 0.80 by k=4" MET, "within 0.05 at
  k=1-2" NOT met at k=2 (the 3B's wall starts at k=2-3). cnt_edit2 0.23 / 0.21 / 0.33 (perception wall; size does little).
  The 3B with the evidence frames (0.787) beats the 7B with all 64 frames (0.717). Figure for the paper: E vs k, three sizes,
  plus the 7B plain line, from this table.
- **231587 DONE (25 min CPU, MaxRSS 15.0 GB of the 16 GB cap; `mmred/qwen2.5-vl-7b/s2_gate/fits/gate_L20_seq16train.npz` + `save_L20_seq16train.json`):**
  seq_len_16 train capture, 19,200 frames / 1,200 groups, fenced_qfirst slot. Held-out by group (val split): L20 acc 0.973 / bal 0.971 /
  **AUC 0.9975**; the plateau L19-L25 is 0.970-0.974 / 0.997; L28 0.968 / 0.996. Saved gate: L20, b = -3.06, train acc 1.000 (separable
  on 19,200 frames x 3,584 features; the held-out 0.973 is the number). Same recipe as the VNBench gate (one N=16 capture, logit > 0).
- **231606 gated smoke DONE (seq_len_8 test, 48 rows; `_scratch/mmred_twopass/smoke_seq8_L20seq16`):** the MMReD L20 gate in the two-pass:
  exact kept set 38/48, mean false frames 0.02, mean missed 0.23 per row, 3.48 blocks kept; accuracy 31/48 vs the oracle's 32/48 on
  the same rows. The two misses that cost an answer: final_app (both rows kept nothing -> read with zero frames -> "Living Room"),
  the type with the lowest held-out AUC (0.928). Everything else matches the oracle row for row. Gated ladder submitted (below).
- [19:50] 231609-231613 `mmred_tp_gated_N{8,16,32,64,128}` (24h_1g x2, 24h_4g x3; same limits as the oracle ladder): two-pass behind
  `gate_L20_seq16train.npz` on the full test split at every N -> `s4_method/seq_len_N_test/twopass_L20seq16`.
- **231593 oracle N=8 DONE (37 min; `s4_method/seq_len_8_test/twopass_oracle/20261017_*`): 0.634 pooled; O8 = E8 for every one of the 24 types
  (identical to `s1u_unit/TABLE_seq8` on the evidence rows: the oracle two-pass IS the evidence-only read, as F3a found on HERBench / MINERVA).**
  Frames read per type at N=8 (mean n_read): k=1 for char_at_frame, room_at_frame, n_char_at_frame, char_on_char_at_frame, n_empty, first_app,
  final_app; 1.4-2.3 for steps_in_room, crowd_count, crowded_room; 3.4-4.2 for char_on_char_{first,final}_app, first_at_room, last_at_room,
  n_room_on_char_{first,final}_app, room_on_char_{first,final}_app; 6.2 who_spend; 8 (= N) for the five whole-video types.
  **P1 refined before N=16..128 exist:** "O flat in N" is a claim about the 7 k=1 types (+ steps_in_room / crowd_count / crowded_room if their
  k stays ~2). For the 3.4-6.2 group the evidence set is a local predicate that holds on more frames as N grows, so O(N) follows E(k(N)) and is
  expected to FALL (E16 already shows it: crowded_room 0.94 -> 0.78, last_at_room 0.68 -> 0.53, n_room_on_char_final_app 0.74 -> 0.62,
  rooms_visited 0.30 -> 0.04): those types are N-wall at N=8 and k-wall at large N. The ladder's n_read-per-N table decides type by type.

- [22:35] 231593-231597 oracle ladder DONE (n311/n313/n305; 0:32/0:43/1:02/1:43/3:11). Table + gate decomposition:
  `outputs/scaleup/mmred/qwen2.5-vl-7b/s4_method/LADDER.md` (script `outputs/_scratch/mmred_twopass/ladder_table.py`).
  O(N) overall 0.634/0.599/0.543/0.512/0.440 vs P 0.515/0.415/0.348/0.285/0.220 (O - P = +0.12/+0.18/+0.20/+0.23/+0.22).
  **P1 verdict.** (a) The seven fixed-k=1 types: O flat at E8 at every N — char_at_frame / room_at_frame / first_app /
  final_app 1.00 at N=8..128 (P at N=128: 0.24/0.12/0.50/0.52); n_char_at_frame 0.74 -> 0.82, n_empty 0.56 -> 0.54,
  char_on_char_at_frame 0.48 -> 0.38 (within +-0.10 of E8). CONFIRMED. (b) The five whole-video types: O = P at every N,
  exactly (same frames read). CONFIRMED by construction. (c) The other twelve types are not fixed-k: the oracle set grows
  with N (first_at_room / last_at_room / who_spend ~0.6 N; the *_on_char_*, crowded_room, crowd_count, steps_in_room
  group 0.15-0.25 N; n_read table in LADDER.md) and O falls as k grows: crowded_room 0.94 -> 0.48, last_at_room
  0.68 -> 0.30, char_on_char_final_app 0.76 -> 0.38, n_room_on_char_final_app 0.74 -> 0.28, room_on_char_first_app
  0.86 -> 0.52, steps_in_room 0.32 -> 0.02, who_spend 0.48 -> 0.16 (N=8 -> 128). The 19:25 "fixed-k" clause was
  mis-scoped (refined at 19:50, before any N >= 16 oracle cell finished): those types are N-wall at N=8 and k-wall at
  long N; the two-pass removes the distractor cost (O - P stays +0.2 to +0.4 on them) but cannot remove the k cost,
  which the reader-size ladder (231585) says only a bigger reader moves. Pooled 12 "N-wall" types: O 0.82/0.77/0.73/
  0.71/0.64 vs P 0.59/0.49/0.45/0.35/0.30. The four-walls page's class column needs a fixed-k / growing-k split
  (artifact change: propose to Tal, not applied).
- [22:35] 231609-231611 gated N=8/16/32 DONE (0:44/1:04/1:40; n307/n308). 231612 (N=64) at 1100/1200; 231613 (N=128)
  at 575/1200 after 2:43 — rate 17.0-17.7 s/row projects 5:40-5:47 against the 6:00 limit; eval.csv is written at the
  end; `scontrol update TimeLimit` refused (users cannot raise). If it TIMEOUTs: resubmit the same cell with
  --time 08:00:00 (within the approved ladder). G overall 0.562/0.547/0.481 (G - P +0.05/+0.13/+0.13; O - G
  0.07/0.05/0.06). **P2 verdict (partial, N <= 32).** Exact-set rows 0.787/0.758/0.631 of 1200; on exact rows G's answer
  equals O's answer in 944/944, 910/910, 757/757 rows (same kept set -> same packed read -> same greedy answer), so all
  gate loss is in the kept set and none in the read: O - G = (1 - exact) x (O - G on inexact rows) to three decimals
  (0.072/0.052/0.062). Pooled 12 N-wall types G - P = +0.11/+0.20/+0.17 (>= +0.10 at every N so far: CONFIRMED to N=32).
  Loss split: the multi-frame types lose via misses (fn 0.6-2.1 per row, fp <= 0.2 at N <= 16; exact rate 0.4-0.6 at
  N=8 -> 0.06-0.44 at N=32) — CONFIRMED; the index-referenced types are exact 0.96-1.00 at N <= 16 (char_at_frame,
  room_at_frame, n_char_at_frame, n_empty, char_on_char_at_frame) and pick up false frames only from N=32 (fp
  0.04-0.22) — the "false frames" clause holds from N=32, not before. The one large index-type loss is final_app:
  G 0.00/0.56/0.18 vs O 1.00. Mechanism (new, verified on the renders): every frame carries a "Step t" caption
  (frame_0008.png reads "Step 8"); the pointwise gate matches the question's step number to the caption for the
  *_at_frame types, and "at the final step" — N is nowhere in the prompt — is unlearnable pointwise, so the seq16-fitted
  gate memorised the training-length caption: at N=8 it keeps nothing (50/50 rows, read with zero frames -> wrong);
  at N=16 it keeps frame 15 = Step 16 in 26/50 and nothing in 22/50; at N=32 it keeps Steps 16-21 (indices 15-20) and
  never Step 32. first_app ("first appear" = Step 1 by construction) is length-invariant: kept {0} in 44/38/43 of 50.
  The gate fit's held-out recall 0.959 = 1 - 1/24 is this one type. The fix is outside the gate (final step = last
  block by index); not applied, reported as a gate finding. O/G/P per type per N and the per-type fp/fn tables are in
  LADDER.md.
- [01:35, 2026-10-18] 231612-231613 gated N=64/128 DONE (3:06 / 5:50 of 6:00; n308). Ladder complete; LADDER.md regenerated
  with all 25 cells. G overall 0.562/0.547/0.481/0.447/0.372 vs P 0.515/0.415/0.348/0.285/0.220 and O 0.634/0.599/0.543/
  0.512/0.440: G - P = +0.05/+0.13/+0.13/+0.16/+0.15, O - G = 0.07/0.05/0.06/0.07/0.07 (the gate costs a constant ~0.06
  at every N while the two-pass gain grows with N). **P2 verdict (final).** (i) Exact-set rows read at O: 944/944, 910/910,
  757/757, 611/611, 478/478 identical answers; exact-set rate 0.79/0.76/0.63/0.51/0.40; O - G = (1 - exact) x (O - G on
  inexact rows) at every N (0.072/0.052/0.062/0.066/0.068). CONFIRMED. (ii) Loss split: index-referenced types lose only via
  false frames (fn = 0.00 at N = 64 and 128 for char_at_frame / room_at_frame / n_char_at_frame / n_empty /
  char_on_char_at_frame; fp 0.40/1.10/0.16/0.82/0.86 at N=64 and 2.16/3.68/1.10/0.36/1.86 at N=128), multi-frame types
  via misses (fn 2-10 per row vs fp 0.1-3). CONFIRMED from N=32 up; at N <= 16 the index types are 0.96-1.00 exact, nothing
  to split. (iii) Pooled 12 N-wall types G - P = +0.11/+0.20/+0.17/+0.24/+0.21: G >= P + 0.10 at every N, including
  N=128 where only G >= P was predicted. CONFIRMED. (iv) The unpredicted cell, G at N=128 on the index types:
  char_at_frame 0.84, room_at_frame 0.66, n_char_at_frame 0.82, n_empty 0.50, char_on_char_at_frame 0.38 (P 0.24/0.12/
  0.50/0.16/0.10; O 1.00/1.00/0.82/0.54/0.38). The gate's per-frame false-positive rate on these grows with N (char_at_frame
  fp per non-evidence frame 0.001 at N=32, 0.006 at N=64, 0.017 at N=128): the seq16 fit saw captions "Step 1".."Step 16"
  only and two/three-digit captions sit outside it; the packed read still finds step t among 2-5 kept frames in 0.5-0.8 of
  the inexact rows because the captions travel with the frames. final_app at N=64/128: the gate now keeps 5.2/12.6 frames
  (fp 4.8/12.4) and the true last frame in 36%/26% of rows; G 0.42/0.30. Whole-video types: G = O = P at every N except
  where_spend N=128 (exact 0.88; 0.28 vs 0.26) and room_empty N=128 (exact 0.98).
  Reading of the ladder for the paper: on the official benchmark the decomposition predicts cell by cell — the two-pass
  restores E exactly on the 7 fixed-k types at every N (flat 1.00 against plain 0.12-0.52 at N=128), removes the
  distractor cost but not the k cost on the 12 growing-k types (O - P +0.2 to +0.4, O still falling with k), and changes
  nothing on the 5 whole-video types; the frozen read adds zero error given the set; the gate's two failure modes are
  named (non-local label "final step" unlearnable pointwise; caption numbers outside the training range). Not done:
  the final-step index fix, any training, any artifact edit. Figure: LADDER.png (plot_ladder.py) beside LADDER.md.
