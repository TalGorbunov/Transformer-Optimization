#!/usr/bin/env bash
#SBATCH --job-name=gs_F8_qlast_gate
#SBATCH --partition=l40s-shared
#SBATCH --qos=4h_0g
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# Sprint F8 (2026-10-14): QUESTION-BLIND gates (fenced_qlast capture) fitted on haystacks B, for the fold-A two-pass read.
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
FITS=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/fits
run_logged "$FITS" python -u experiments/gate_fit.py --runs "outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/native_mp151200/planted_N16/fenced_qlast/20261014_224310_181991/" --save-gate "$FITS/gate_qlast_L20_fitB.npz" --save-layer 20 --train-groups-file sbatch/lib/splits/vnbench_haystacks_B.txt --out "$FITS/qlast_save_L20_fitB.json"
run_logged "$FITS" python -u experiments/gate_fit.py --runs "outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/native_mp151200/planted_N16/fenced_qlast/20261014_224310_181991/" --save-gate "$FITS/gate_qlast_L12_fitB.npz" --save-layer 12 --train-groups-file sbatch/lib/splits/vnbench_haystacks_B.txt --out "$FITS/qlast_save_L12_fitB.json"
