#!/usr/bin/env bash
#SBATCH --job-name=b1_train
#SBATCH --partition=l40s-public,a100-public
#SBATCH --nodes=1
#SBATCH --qos=4d_1g
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%j.out
# Partition: only nodes without an owner partition (n322 and the a100 nodes). On n321 the owners' contrib jobs
# preempt ours, and this python cannot resume: two 8-epoch trainers restarted from zero three times (2026-12-10).
# MECHANISM cell B1 (outputs/mechanism/CAMPAIGN_BRIEF.md): plain LoRA SFT on official MMReD, train seq_len <= 16,
# the paper's layout, no fence, no gate. The trainer was retired from the root on 2026-10-20 and runs from the
# frozen copy: legacy/v2/experiments/train.py --no-fence --layout paper (P2 recipe: r 8, alpha 32, lr 2e-4).
# Anchor: none (a NEW baseline row). The adapter is saved at every improving epoch, so a walltime kill keeps the best.
# Knobs (env; no commas; lists via files): CONFIGS_FILE (the two configs that have a val split) QTYPES_FILE
#   SEED (0) EPOCHS (5) LIMIT (train rows per config; empty = all) VAL_LIMIT (100) EXTRA OUTPUT
# Prefer l40s/h200 over the 40 GB a100 (N=16 at 512 px is ~5.3 K tokens with gradients). Submit:
#   SLURM_SUBMIT_DIR=$PWD DRY_RUN=1 bash sbatch/mechanism/b1_train.sbatch
#   sbatch -p l40s-shared --qos=2h_2g --time=01:30:00 --export=ALL,LIMIT=40,EPOCHS=1,VAL_LIMIT=20,OUTPUT=outputs/_scratch/b1_train sbatch/mechanism/b1_train.sbatch
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
CONFIGS_FILE="${CONFIGS_FILE:-legacy/v2/sbatch/lib/splits/configs_train_8_16.txt}"
SEED="${SEED:-0}"
mapfile -t cfgs < <(grep -vE '^\s*#|^\s*$' "$CONFIGS_FILE")
for c in "${cfgs[@]}"; do stage_split "${c}_train"; stage_split "${c}_val"; done
OUTPUT="${OUTPUT:-outputs/mechanism/b1_lora/train/seed${SEED}}"
QT_ARGS=(); if [ -n "${QTYPES_FILE:-}" ]; then mapfile -t qt < <(grep -vE '^\s*#|^\s*$' "$QTYPES_FILE"); QT_ARGS=(--qtypes "${qt[@]}"); fi
run_logged "$OUTPUT" python -u legacy/v2/experiments/train.py \
    --data-root "$DATA_ROOT" --configs "${cfgs[@]}" "${QT_ARGS[@]}" --no-fence --layout paper --gate none \
    --seed "$SEED" --epochs "${EPOCHS:-5}" ${LIMIT:+--limit "$LIMIT"} --val-limit "${VAL_LIMIT:-100}" ${EXTRA:-} \
    --output "$OUTPUT"
