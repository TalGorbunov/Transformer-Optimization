# outputs/mechanism — INDEX

The mechanism-paper experiment programme (2026-12). Brief: `CAMPAIGN_BRIEF.md`; log: `STATE.md`; job ledger:
`jobs.tsv` (untracked). Run dirs: `outputs/mechanism/<cell>/...`.

| cell | experiment | canonical run | headline |
|---|---|---|---|
| M1 | share law on every MMReD type with fillers (Qwen-7B, N = 8..128) | `m1/photo/`; tables `m1/SHARE_LAW_<type>.md` | every type follows the k/N share form (e^s 1.79 needle, 0.99-1.18 counting); gated filler mass 0 at every N |
| M2 | share law on a second backbone (InternVL3.5-8B, one tile per frame) | `m2/photo_reslo/vnbench/` (5 modules), `m2/photo_reslo_layers/vnbench/` (36 modules), `m2/photo/mmred/`; tables `m2/SHARE_LAW_vnbench_reslo.md`, `m2/PREFERENCE_vnbench.md`, `m2/PREFERENCE_vnbench_all_modules.md` | the law's form holds on both backbones; the preference constant is backbone- and dataset-specific (InternVL VNBench e^s at most 1.33 over 36 modules, Qwen 1.94 at L20; InternVL MMReD 2.4-2.5). Claim reworded 2026-12-10 |
| M3 | flip test on five MMReD types (Qwen-7B, plain / qfirst / gated) | `m3/hahn/seq_len_{8,16,32,64}/`, `m3/hahn/seq_len_128_unfenced/` (plain, qfirst); tables `m3/ALPHA_N8-64.md`, `m3/ALPHA_N8-128.md` | influence falls with N on every type (plain alpha 0.45-0.99 at L20 over N = 8..128); the gate removes the N dependence; on growing-count types a decay in the count remains. Claim reworded 2026-12-09. Gated N = 128 pending (job 346253) |
| M4 | ablation test on VNBench (Qwen-7B, InternVL3.5-8B one tile) | `m4/`; tables `m4/ALPHA_qwen.md`, `m4/ALPHA_internvl_reslo.md` | plain alpha positive (Qwen 9 of 9 intervals above 0, InternVL 8 of 9); gated within 0.08 of 0 |
| B1 | plain LoRA, train seq <= 16, test 8..128, 3 seeds | `b1_lora/train_ep8/seed<s>/` (training, jobs 349460, 350146-47), `b1_lora/eval_3ep/` (3-epoch adapters) | not decided: the 8-epoch runs must first pass the "not undertrained" rule (STATE 2026-12-10 11:30) |
| B2 | frame selection by SigLIP top-k against the gate | `b2/vnbench/`, `b2/mmred/`; table `b2/SELECTION_mmred.md` | SigLIP top-k below G on both (VNBench N = 64 0.69-0.73 against 0.868; MMReD seq 64 0.30-0.32 against 0.446) |
| B3 | a larger frozen reader (32B) | `b3/vnbench/`, `b3/mmred_constrained/`; tables `b3/SCALE_vnbench.md`, `b3/SCALE_mmred_constrained.md` | the 32B falls with N too: VNBench 0.864 -> 0.758; MMReD (constrained readout) 0.665 -> 0.344 |
| C1 | decomposition T / E / P / O / G with held-out gates | `c1/vnbench_N64/`, `c1/vnbench_N128/`, `c1/mmred_seq8/`, `c1/mmred_seq64/`, gates `c1/gates/`; table `c1/DECOMPOSITION.md` | G - P +0.151 / +0.192 (VNBench N = 64 / 128), +0.045 / +0.162 (MMReD seq 8 / 64); every interval excludes 0 |
| C2 | position control (kept frames at far positions) | `c2/vnbench_N64/`, `c2/mmred_seq64/`; tables `c2/POSITIONS_vnbench_N64.md`, `c2/POSITIONS_mmred_seq64.md` | far - P +0.151 of O - P +0.161 (VNBench N = 64); MMReD seq 64 far - P +0.250 of O - P +0.228 |
