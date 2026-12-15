#!/usr/bin/env bash
#SBATCH --job-name=b1_eval
#SBATCH --partition=l40s-public,a100-public
#SBATCH --nodes=1
#SBATCH --qos=24h_1g
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%j.out
# Partition: only nodes without an owner partition (n322 and the a100 nodes). On n321 the owners' contrib jobs
# preempt ours, and this python cannot resume: two 8-epoch trainers restarted from zero three times (2026-12-10).
# MECHANISM cell B1 (outputs/mechanism/CAMPAIGN_BRIEF.md): a plain-LoRA adapter from b1_train.sbatch read on the
# official test splits in the paper's layout (--arm plain), one split after another in one job. --adapter was
# retired from the root on 2026-10-20: legacy/v2/experiments/evaluate.py --adapter. That script writes eval.csv
# only at the end of a split, so NLIST is kept short enough that a kill costs one split.
# Knobs (env; no commas): ADAPTER (required: <train run dir>/adapter) SEED (names the run dir) NLIST ("8 16 32 64")
#   LIMIT (rows after the class-interleaved order; empty = the full split) EXTRA OUTPUT_ROOT
# Mask-free prompts: N=128 at 512 px is ~41.8 K tokens and fits a 40 GB A100 in 4-bit. Submit:
#   SLURM_SUBMIT_DIR=$PWD DRY_RUN=1 ADAPTER=x bash sbatch/mechanism/b1_eval.sbatch
#   sbatch -p a100-public --qos=2h_2g --time=01:00:00 --export=ALL,ADAPTER=<dir>,NLIST=8,LIMIT=20,OUTPUT_ROOT=outputs/_scratch/b1_eval sbatch/mechanism/b1_eval.sbatch
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
ADAPTER="${ADAPTER:?ADAPTER=<train run dir>/adapter is required}"
SEED="${SEED:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/mechanism/b1_lora/eval/seed${SEED}}"
read -r -a NS <<< "${NLIST:-8 16 32 64}"
for N in "${NS[@]}"; do
  SPLIT="seq_len_${N}_test"
  stage_split "$SPLIT"
  run_logged "$OUTPUT_ROOT/$SPLIT" python -u legacy/v2/experiments/evaluate.py --dataset mmred \
      --data-root "$DATA_ROOT" --config "seq_len_${N}" --split test --adapter "$ADAPTER" --arm plain \
      ${LIMIT:+--limit "$LIMIT"} ${EXTRA:-} --output "$OUTPUT_ROOT/$SPLIT"
done
