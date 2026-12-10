#!/usr/bin/env bash
#SBATCH --job-name=parity_attn
#SBATCH --partition=a100-public
#SBATCH --qos=12h_4g
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%j.out
# The restructure's A/B proof for R10 (outputs/restructure/CAMPAIGN_BRIEF.md): experiments/probe_attention.py of the
# frozen copy (side A, legacy/v3: q_proj / k_proj hooks + the M-RoPE recomputation) and of the tree under test
# (side B: core.attention.AttentionRows) on the same rows, one after the other in ONE job on ONE GPU, then
# sbatch/lib/attention_diff.py: samples.csv equal row for row, every per-head mass within TOLERANCE.
# Cell: VNBench planted N=64, plain arm, LIMIT rows per task at the ladder's 151,200 px bound (the share-law cell;
#   stored anchor at L20: needle mass 0.030 -> 0.005 over N = 8 -> 128, job 177467).
# Knobs (env; no commas): SIDE_A (legacy/v3)  SIDE_B (.)  LIMIT (20 rows per task)  N (64)  TOLERANCE (2e-3)  OUT_BASE
# Submit:
#   SLURM_SUBMIT_DIR=$PWD DRY_RUN=1 bash sbatch/parity_attention.sbatch
#   sbatch --nodes=1 -p a100-public --qos=12h_4g --time=03:00:00 sbatch/parity_attention.sbatch
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
SIDE_A="${SIDE_A:-legacy/v3}"; SIDE_B="${SIDE_B:-.}"
OUT_BASE="${OUT_BASE:-outputs/restructure/parity_attention/$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}}"
ARGS=(--dataset vnbench --data-root "$(dataset_root vnbench)" --protocol planted --n-frames "${N:-64}" --arm plain
      --max-pixels 151200 --limit "${LIMIT:-20}")
for SIDE in A B; do
  if [ "$SIDE" = A ]; then CODE="$SIDE_A"; else CODE="$SIDE_B"; fi
  run_logged "$OUT_BASE/$SIDE" python -u "$CODE/experiments/probe_attention.py" "${ARGS[@]}" --output "$OUT_BASE/$SIDE"
done
[ "${DRY_RUN:-0}" = "1" ] && exit 0
python sbatch/lib/attention_diff.py --cell "vnbench planted N=${N:-64} plain" --a "$OUT_BASE/A" --b "$OUT_BASE/B" \
    --tolerance "${TOLERANCE:-2e-3}" | tee "$OUT_BASE/PARITY.md"
exit "${PIPESTATUS[0]}"
