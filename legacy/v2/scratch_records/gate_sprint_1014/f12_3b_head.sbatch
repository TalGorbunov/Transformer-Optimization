#!/usr/bin/env bash
#SBATCH --job-name=gs_F12_3b_head
#SBATCH --partition=l40s-shared
#SBATCH --qos=4h_0g
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# Sprint F12 (2026-10-15): is the 3B's MMReD relevance gap (logistic L23 0.846 / 0.934 vs the 7B's 0.968 / 0.996) a head
# limit? Same capture, 5-fold by group: MLP head at the best layers and one concatenated head over three layers.
# Knobs: LAYERS ("22 23 24" space-separated, the MLP layers), CONCAT ("20 24 28"), RUN (capture dir).
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
RUN="${RUN:-outputs/diag/gate/N8_train/fenced_qfirst/20261015_000211_182138}"
FITS=outputs/diag/fits
for L in ${LAYERS:-23}; do
  run_logged "$FITS" python -u experiments/gate_fit.py --runs "$RUN" --folds 5 --group-by group --model mlp --out "$FITS/head_3b_seq8_mlp_L${L}_5fold.json" --concat-layers "$L"
done
run_logged "$FITS" python -u experiments/gate_fit.py --runs "$RUN" --folds 5 --group-by group --concat-layers ${CONCAT:-20 24 28} --out "$FITS/head_3b_seq8_concat_5fold.json"
run_logged "$FITS" python -u experiments/gate_fit.py --runs "$RUN" --folds 5 --group-by group --model mlp --concat-layers ${CONCAT:-20 24 28} --out "$FITS/head_3b_seq8_concat_mlp_5fold.json"
