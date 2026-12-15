#!/usr/bin/env bash
#SBATCH --job-name=gs_F9b_her16_1mp_fit
#SBATCH --partition=l40s-shared
#SBATCH --qos=4h_0g
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# Sprint F9b (2026-10-15): per-layer relevance fit on the HERBench isolated N=16 capture at 1 MP (28 layers, 100 rows per
# task), 5-fold by video. Comparator: the native-resolution isolated N=16 fit (L20 acc 0.806 / AUC 0.774, 16,432 frames).
# Knobs: RUN (capture dir, required), OUT (json path).
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
: "${RUN:?capture dir}"
OUT="${OUT:-outputs/scaleup/herbench/qwen2.5-vl-7b/s2_fit/layers28_isolated_N16_mp1003520_5fold.json}"
run_logged "$(dirname "$OUT")" python -u experiments/gate_fit.py --runs "$RUN" --folds 5 --group-by group --per-qtype --out "$OUT"
