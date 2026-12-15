#!/usr/bin/env bash
# Week-2 items 1-3 (Tal, 2026-10-11 evening: "do 1-3 for now"). Run from the repo root after the smoke passed
# (176721: steps 1-2 passed, node n306 crawled on NFS; 177258 reruns steps 3-9 elsewhere).
# JOBS="<cell> <cell>" submits only those cells (the two fold jobs went out first; their path is smoke step 1).
# 8 single-GPU jobs spread over the free QOS slots (preflight 19:20: 12h_4g 3, 24h_1g 4, 4d_1g 8; a100-public idle).
set -euo pipefail
cd /home/tal.gorbunov/projects/Transformer-Optimization
unset DRY_RUN
LEDGER=outputs/scaleup/jobs.tsv
G=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/fits
P="a100-public,l40s-public,l40s-shared"
EXCLUDE="--exclude=n306"   # n306: co-tenants saturated its NFS on 2026-10-11 evening (imports > 170 s vs 49 s)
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
  jid=$(env "$@" sbatch -p "$P" $EXCLUDE --qos="$qos" --time="$time" --export=ALL sbatch/${WRAPPER:-scaleup_cells.sbatch} | awk '{print $NF}')
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t\n' "$jid" "$stage" "$cell" "$ds" "$bb" "$NOW" "$P" "$qos" "$note" "running" >> "$LEDGER"
  echo "$jid $stage $cell ($qos $time)"
}
C4="week-2 item 1 (cell 8, frozen): two-pass read = fenced scan + fitted gate, then the kept frames read unfenced in the official layout; planted N=8-128"
submit s4 vnbench_twopass_foldA_N8-128 vnbench qwen2.5-vl-7b 12h_4g 10:00:00 "$C4; fold A rows read with the gate fitted on fold B" -- \
    STAGE_DATA=0 DATASET=vnbench STAGE=s4 NLIST="8 16 32 64 128" PER_QTYPE=0 MAX_PIXELS=151200 GATE_NPZ=$G/gate_L20_fitB.npz GATE_TAG=_foldA EXTRA="--qids-file sbatch/lib/splits/qids_vnbench_foldA.txt"
submit s4 vnbench_twopass_foldB_N8-128 vnbench qwen2.5-vl-7b 12h_4g 10:00:00 "$C4; fold B rows read with the gate fitted on fold A" -- \
    STAGE_DATA=0 DATASET=vnbench STAGE=s4 NLIST="8 16 32 64 128" PER_QTYPE=0 MAX_PIXELS=151200 GATE_NPZ=$G/gate_L20_fitA.npz GATE_TAG=_foldB EXTRA="--qids-file sbatch/lib/splits/qids_vnbench_foldB.txt"
submit s4 vnbench_twopass_oracle_N8-128 vnbench qwen2.5-vl-7b 12h_4g 05:00:00 "$C4; ORACLE gate (labels) = the two-pass ceiling, should match regime E" -- \
    STAGE_DATA=0 DATASET=vnbench STAGE=s4 NLIST="8 16 32 64 128" PER_QTYPE=0 MAX_PIXELS=151200
submit s1 vnbench_planted_plain_letters_N8-16 vnbench qwen2.5-vl-7b 24h_1g 03:00:00 "week-2 item 3 control: --readout letters on Qwen (dense) vs the generated-letter rows 0.84 / 0.79 = readout agreement" -- \
    STAGE_DATA=0 DATASET=vnbench STAGE=s1 ARM=plain NLIST="8 16" PER_QTYPE=0 MAX_PIXELS=151200 READOUT=letters
submit s1 vnbench_planted_plain_letters_N8-64_reslo vnbench internvl3.5-8b 24h_1g 05:00:00 "week-2 item 3: InternVL3.5-8B plain ladder with the forced-choice letter readout (its generated answers were prose); --res lo, dense path" -- \
    STAGE_DATA=0 DATASET=vnbench BACKBONE=internvl3.5-8b STAGE=s1 ARM=plain NLIST="8 16 64" PER_QTYPE=0 READOUT=letters EXTRA="--res lo"
submit s3 vnbench_planted_gated_letters_N8-64_reslo vnbench internvl3.5-8b 24h_1g 06:00:00 "week-2 item 3: InternVL3.5-8B oracle-gated ladder with the letter readout (one masked forward per row); --res lo, dense path" -- \
    STAGE_DATA=0 DATASET=vnbench BACKBONE=internvl3.5-8b STAGE=s3 NLIST="8 16 64" PER_QTYPE=0 READOUT=letters EXTRA="--res lo"
WRAPPER=probe_attention.sbatch submit s5 vnbench_photo_plain_N8-128 vnbench qwen2.5-vl-7b 24h_1g 05:00:00 "week-2 item 2: attention photograph (mass on needle / haystack / prompt+sink per head x layer at the answer row) on the plain planted read, 20 rows per task per N = the share law's input" -- \
    STAGE_DATA=0 DATASET=vnbench ARM=plain NLIST="8 16 32 64 128" MAX_PIXELS=151200 LIMIT=20 NOBLOCK=1
WRAPPER=probe_attention.sbatch submit s5 vnbench_photo_gated_N16-128 vnbench qwen2.5-vl-7b 4d_1g 04:00:00 "week-2 item 2 control: the photograph under the oracle-gated fence (needle mass with the haystack hidden)" -- \
    STAGE_DATA=0 DATASET=vnbench ARM=gated NLIST="16 128" MAX_PIXELS=151200 LIMIT=20 NOBLOCK=1
squeue -u $USER -h -o "%i %T %q %P %l %R"
