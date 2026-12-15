#!/usr/bin/env bash
# Week-3 cells (Tal, 2026-10-12: "yeah do all three"): the two-pass read under the uniform protocol (try-0 curve + the
# circular four-try score at N=64 / 256) and variant 2 of the read (original positions) on the planted ladder.
# Run from the repo root after smoke 177989 (uniform paths, N=256) and 177988 (variant 2) passed.
# JOBS="<cell> <cell>" submits only those cells. Slots (preflight 09:20): 12h_4g 3, 24h_1g 4, 4d_1g 8; a100-public idle.
set -euo pipefail
cd /home/tal.gorbunov/projects/Transformer-Optimization
unset DRY_RUN
LEDGER=outputs/scaleup/jobs.tsv
G=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/fits
P="a100-public,l40s-public,l40s-shared"
JOBS="${JOBS:-}"
NOW=$(date '+%Y-%m-%d %H:%M')
submit() {   # submit <stage> <cell> <dataset> <backbone> <qos> <time> <note> -- <env assignments...>
  local stage=$1 cell=$2 ds=$3 bb=$4 qos=$5 time=$6 note=$7; shift 8
  if [ -n "$JOBS" ]; then
    case " $JOBS " in
      *" $cell "*) ;;
      *) return 0 ;;
    esac
  fi
  local jid
  jid=$(env "$@" sbatch -p "$P" --qos="$qos" --time="$time" --export=ALL sbatch/scaleup_cells.sbatch | awk '{print $NF}')
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t\n' "$jid" "$stage" "$cell" "$ds" "$bb" "$NOW" "$P" "$qos" "$note" "running" >> "$LEDGER"
  echo "$jid $stage $cell ($qos $time)"
}
COMMON="STAGE_DATA=0 STAGE=s4 PER_QTYPE=0 MAX_PIXELS=151200"
U="week-3 cell 2a: two-pass (fitted gate) under the UNIFORM protocol, try 0; the method's curve on the benchmark's own sampling"
submit s4 vnbench_uniform_twopass_foldA_N16-256 vnbench qwen2.5-vl-7b 12h_4g 10:00:00 "$U; fold A rows, gate fitted on fold B" -- \
    $COMMON DATASET=vnbench PROTOCOL=uniform NLIST="16 64 128 256" GATE_NPZ=$G/gate_L20_fitB.npz GATE_TAG=_foldA EXTRA="--qids-file sbatch/lib/splits/qids_vnbench_foldA.txt"
submit s4 vnbench_uniform_twopass_foldB_N16-256 vnbench qwen2.5-vl-7b 12h_4g 10:00:00 "$U; fold B rows, gate fitted on fold A" -- \
    $COMMON DATASET=vnbench PROTOCOL=uniform NLIST="16 64 128 256" GATE_NPZ=$G/gate_L20_fitA.npz GATE_TAG=_foldB EXTRA="--qids-file sbatch/lib/splits/qids_vnbench_foldB.txt"
C="week-3 cell 2b: two-pass (fitted gate), uniform, ALL FOUR option orders -> experiments/vnbench_circular.py on the two folds pooled = the leaderboard method row"
submit s4 vnbench4_uniform_twopass_foldA_N64 vnbench4 qwen2.5-vl-7b 12h_4g 06:00:00 "$C; N=64 fold A" -- \
    $COMMON DATASET=vnbench4 PROTOCOL=uniform NLIST="64" GATE_NPZ=$G/gate_L20_fitB.npz GATE_TAG=_foldA EXTRA="--qids-file sbatch/lib/splits/qids_vnbench4_foldA.txt"
submit s4 vnbench4_uniform_twopass_foldB_N64 vnbench4 qwen2.5-vl-7b 24h_1g 06:00:00 "$C; N=64 fold B" -- \
    $COMMON DATASET=vnbench4 PROTOCOL=uniform NLIST="64" GATE_NPZ=$G/gate_L20_fitA.npz GATE_TAG=_foldB EXTRA="--qids-file sbatch/lib/splits/qids_vnbench4_foldB.txt"
M="$C; N=256 (every needle in view) with --merge-kept-runs: one kept frame per needle-second (the 6.4 fps grid samples a 1 s needle 6-7 times; unmerged try-0 N=256 = 0.836, counting pays)"
submit s4 vnbench4_uniform_twopass_merged_foldA_N256 vnbench4 qwen2.5-vl-7b 24h_1g 18:00:00 "$M; fold A" -- \
    $COMMON DATASET=vnbench4 PROTOCOL=uniform NLIST="256" MERGE=1 GATE_NPZ=$G/gate_L20_fitB.npz GATE_TAG=_foldA EXTRA="--qids-file sbatch/lib/splits/qids_vnbench4_foldA.txt"
submit s4 vnbench4_uniform_twopass_merged_foldB_N256 vnbench4 qwen2.5-vl-7b 24h_1g 18:00:00 "$M; fold B" -- \
    $COMMON DATASET=vnbench4 PROTOCOL=uniform NLIST="256" MERGE=1 GATE_NPZ=$G/gate_L20_fitA.npz GATE_TAG=_foldB EXTRA="--qids-file sbatch/lib/splits/qids_vnbench4_foldB.txt"
V="week-3 cell 3: variant 2 of the two-pass read (--two-pass-positions original: kept frames at their full-prompt positions), planted N=8-128"
submit s4 vnbench_twopass_original_foldA_N8-128 vnbench qwen2.5-vl-7b 24h_1g 08:00:00 "$V; fold A" -- \
    $COMMON DATASET=vnbench NLIST="8 16 32 64 128" POSITIONS=original GATE_NPZ=$G/gate_L20_fitB.npz GATE_TAG=_foldA EXTRA="--qids-file sbatch/lib/splits/qids_vnbench_foldA.txt"
submit s4 vnbench_twopass_original_foldB_N8-128 vnbench qwen2.5-vl-7b 4d_1g 08:00:00 "$V; fold B" -- \
    $COMMON DATASET=vnbench NLIST="8 16 32 64 128" POSITIONS=original GATE_NPZ=$G/gate_L20_fitA.npz GATE_TAG=_foldB EXTRA="--qids-file sbatch/lib/splits/qids_vnbench_foldB.txt"
# ---- read-geometry ablations (Tal 2026-10-13 "i like the 3 ablation you suggested lets run them"): planted N=16/64/128, both folds
A="week-3 cell 4: read-geometry ablation on the two-pass read (same fitted gate, same kept frames), planted N=16/64/128"
geom() {   # geom <arm-name> <qos-A> <qos-B> <note> -- <geometry env>
  local arm=$1 qosA=$2 qosB=$3 note=$4; shift 5
  submit s4 "vnbench_twopass_${arm}_foldA_N16-128" vnbench qwen2.5-vl-7b "$qosA" 04:00:00 "$A; $note; fold A" -- \
      $COMMON DATASET=vnbench NLIST="16 64 128" "$@" GATE_NPZ=$G/gate_L20_fitB.npz GATE_TAG=_foldA EXTRA="--qids-file sbatch/lib/splits/qids_vnbench_foldA.txt"
  submit s4 "vnbench_twopass_${arm}_foldB_N16-128" vnbench qwen2.5-vl-7b "$qosB" 04:00:00 "$A; $note; fold B" -- \
      $COMMON DATASET=vnbench NLIST="16 64 128" "$@" GATE_NPZ=$G/gate_L20_fitA.npz GATE_TAG=_foldB EXTRA="--qids-file sbatch/lib/splits/qids_vnbench_foldB.txt"
}
geom fenced                   12h_4g 12h_4g "packed positions, frames cannot see each other (cross-frame attention ablation)" -- MASK=fenced
geom reset_fenced             12h_4g 24h_1g "block-0 positions for every kept block + fence = the fenced read of the kept frames, question last" -- POSITIONS=reset MASK=fenced
geom reset_fenced_ts          24h_1g 24h_4g "reset + fence + a timestamp caption per frame: does text restore order and count" -- POSITIONS=reset MASK=fenced CAPTIONS=timestamps
geom packed-far-question      24h_4g 24h_4g "frames packed, the question at its full-prompt distance" -- POSITIONS=packed-far-question
geom spread-adjacent-question 4d_1g  4d_1g  "frames at their full-prompt positions, the question right after the last one" -- POSITIONS=spread-adjacent-question
squeue -u $USER -h -o "%i %T %q %P %l %R"
