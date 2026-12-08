# MECHANISM — state log (append-only, newest last)

Brief: `outputs/mechanism/CAMPAIGN_BRIEF.md`. One entry before and after every job (job id, run dir, verdict);
each cell's verdict is written against its band.

## 2026-12-08 — campaign opened

Pre-authorised by Tal (2026-12-08), every cell of the brief's table including GPU submission. Dependencies:
B1 needs nothing; B2, B3, C1, C2 need R8; M1–M4 need R10 + R11 (`outputs/restructure/STATE.md`).

The "band" column of the brief is the agent's reading of the plan: the plan states each cell's "changes the claim
if" rule; the band is its complement plus the stored anchors. A verdict is `in band`, `changes the claim` (stop
and report) or `inconclusive` (with the reason).

## Cells

| cell | status | jobs | run dirs | verdict |
|---|---|---|---|---|
| S0 | pending | | | |
| M1 | blocked on R10 + R11 | | | |
| M2 | blocked on R10 + R11 | | | |
| M3 | blocked on R10 + R11 | | | |
| M4 | blocked on R10 + R11 | | | |
| B1 | smoke pending | | | |
| B2 | blocked on R8 | | | |
| B3 | blocked on R8 | | | |
| C1 | blocked on R8 | | | |
| C2 | blocked on R8 | | | |

## Log
