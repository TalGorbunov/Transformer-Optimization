# outputs/multiframe — INDEX

Multi-frame reasoning campaign (2026-12). Brief: `CAMPAIGN_BRIEF.md`; log: `STATE.md`.

| cell | experiment | canonical run | headline |
|---|---|---|---|
| S1 / S2 (MMReD) | stored runs regrouped by how many frames the answer depends on | table `stored/S1_S2_mmred.md` (script beside it) | tuned reader, N = 8 -> 128: one-frame 0.93 -> 0.64, flat behind oracle sets; all-decide types fall with or without selection (count 0.58 -> 0.01, not a count 0.85 -> 0.46). By frames shown: frozen not-a-count 1.00 -> 0.20, tuned 1.00 -> 0.59 (0.80 at 9-16) |
| S1 (VNBench, HERBench) | stored per-task tables regrouped by class, frozen 7B | table `stored/S1_video.md` (script beside it) | N = 8 -> 128, every frame: VNBench retrieval 0.98 -> 0.95, counting 0.79 -> 0.48, ordering 0.92 -> 0.66; behind oracle sets all three flat (0.98, 0.96 -> 0.92, 0.99). HERBench TSO 0.56 -> 0.31, oracle 0.70 flat |
| S3 | answers of every stored one-frame-edit pair (M3 MMReD, M4 VNBench) | table `stored/S3_flip_answers.md` (script beside it) | MMReD, only evidence visible: answer follows the edit on 150 / 150 one-frame pairs, 17 / 143 first-in-room, 21 / 83 and 21 / 87 counting, 1 / 109 rooms-visited. VNBench, every frame, a needle removed: retrieval answer changes on 0.69-0.80, counting on 0.41-0.49 of pairs answered right before |
| S2, by lead | the six comparison types by frames shown x the winner's lead (share of frames) | table `stored/S2_margin.md` (script beside it) | tuned reader, at most 16 frames: accuracy follows the lead (0.61-0.71 below 0.20, 0.91-0.94 at 0.20-0.40, 0.98-1.00 above) and not the number of frames; past 16 frames it also falls with frames at small leads. Frozen: "least" questions at 0.10 everywhere |
