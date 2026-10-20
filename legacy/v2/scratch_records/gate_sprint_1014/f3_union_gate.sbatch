#!/usr/bin/env bash
#SBATCH --job-name=gs_F3_union_gate
#SBATCH --partition=l40s-shared
#SBATCH --qos=4h_0g
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# Sprint F3 (2026-10-14): the union probe (VNBench + HERBench + MMReD labels) saved as deployable gates at L20 and L12.
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
VN16=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/native_mp151200/planted_N16/fenced_qfirst/20261011_100157_175646
HER16=outputs/scaleup/herbench/qwen2.5-vl-7b/s2_gate/native/isolated_N16/fenced_qfirst/20260930_001155_165161
MM8=outputs/diag/gate/N8_train/fenced_qfirst/20260922_153218_156692
MM16=outputs/diag/gate/N16_train/fenced_qfirst/20260922_155747_156696
FITS=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/fits
run_logged "$FITS" python -u experiments/gate_fit.py --runs "$VN16" "$HER16" "$MM8" "$MM16" --save-gate "$FITS/gate_L20_union.npz" --save-layer 20 --out "$FITS/union_save_L20.json"
run_logged "$FITS" python -u experiments/gate_fit.py --runs "$VN16" "$HER16" "$MM8" "$MM16" --save-gate "$FITS/gate_L12_union.npz" --save-layer 12 --out "$FITS/union_save_L12.json"
