#!/usr/bin/env bash
# MMReD two-pass ladder: usage  sbatch/mmred_ladder_submit.sh oracle|gated   (run from the repo root; DRY=1 prints the sbatch lines)
set -u
ARM_KIND="${1:?oracle|gated}"
S4=outputs/scaleup/mmred/qwen2.5-vl-7b/s4_method
GATE=outputs/scaleup/mmred/qwen2.5-vl-7b/s2_gate/fits/gate_L20_seq16train.npz
if [ "$ARM_KIND" = oracle ]; then
  SUB=twopass_oracle; EXTRA_ARGS="--two-pass --max-seq-tokens 60000"
  declare -A QOS=([8]=12h_4g [16]=12h_4g [32]=12h_4g [64]=24h_1g [128]=24h_1g)
else
  [ -f "$GATE" ] || { echo "missing $GATE"; exit 2; }
  SUB=twopass_L20seq16; EXTRA_ARGS="--two-pass --max-seq-tokens 60000 --gate-npz $GATE"
  declare -A QOS=([8]=24h_1g [16]=24h_1g [32]=24h_4g [64]=24h_4g [128]=24h_4g)
fi
declare -A TIME=([8]=01:30:00 [16]=02:00:00 [32]=03:00:00 [64]=04:00:00 [128]=06:00:00)
for N in 8 16 32 64 128; do
  NAME="mmred_tp_${ARM_KIND}_N${N}"
  CMD=(sbatch --parsable -p a100-public,l40s-public --qos="${QOS[$N]}" --time="${TIME[$N]}" --job-name="$NAME"
       --export=ALL,DATASET=mmred,SPLIT=seq_len_${N}_test,ARM=gated,FAST=1,OUTPUT=$S4/seq_len_${N}_test/$SUB sbatch/evaluate.sbatch)
  if [ "${DRY:-0}" = 1 ]; then echo "EXTRA=\"$EXTRA_ARGS\" ${CMD[*]}"; continue; fi
  JID=$(EXTRA="$EXTRA_ARGS" "${CMD[@]}")
  echo "$JID $NAME ${QOS[$N]} ${TIME[$N]}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$JID" s4 "$NAME" mmred qwen2.5-vl-7b "$(date '+%Y-%m-%d %H:%M')" "a100-public,l40s-public" "${QOS[$N]}" \
    "MMReD two-pass ladder ($ARM_KIND gate): seq_len_${N} test, all 1200 rows, fast fenced scan + packed re-read -> $S4/seq_len_${N}_test/$SUB" pending >> outputs/scaleup/jobs.tsv
done
