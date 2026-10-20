#!/usr/bin/env bash
#SBATCH --job-name=gs_F13_derived_labels
#SBATCH --partition=l40s-shared
#SBATCH --qos=4h_0g
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# Sprint F13 (2026-10-15): reader-derived labels (judge rank x answer cardinality) vs construction labels, F10 capture.
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
CAP=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/native_mp151200/planted_N16/fenced_qfirst_judge/20261014_232403_182063
OUT=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/fits/DERIVED_LABELS_L20_L12.md
run_logged "$(dirname "$OUT")" python -u outputs/_scratch/gate_sprint_1014/derived_labels.py --capture "$CAP" --out "$OUT"
