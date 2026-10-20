#!/usr/bin/env bash
#SBATCH --job-name=gs_D2_head
#SBATCH --partition=l40s-shared
#SBATCH --qos=4h_0g
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# Sprint D2 (2026-10-14): is the logistic head the limit? Same VNBench captures, same folds, three heads:
#   PART=loto : leave-one-task-out on planted N16 — logistic (reference, same code) / MLP / concat 12+20+24 logistic / concat MLP
#   PART=fold : 2-fold by haystack, train N16 test N16+N64 (the 0.989 row) — MLP / concat logistic / concat MLP
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
VN16=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/native_mp151200/planted_N16/fenced_qfirst/20261011_100157_175646
VN64=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/native_mp151200/planted_N64/fenced_qfirst/20261011_103106_175646
FITS=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/fits
case "${PART:-loto}" in
  loto)
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$VN16" --leave-one-task-out --out "$FITS/head_loto_logistic.json"
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$VN16" --leave-one-task-out --model mlp --out "$FITS/head_loto_mlp.json"
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$VN16" --leave-one-task-out --concat-layers 12 20 24 --out "$FITS/head_loto_concat_logistic.json"
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$VN16" --leave-one-task-out --concat-layers 12 20 24 --model mlp --out "$FITS/head_loto_concat_mlp.json" ;;
  fold)
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$VN16" "$VN64" --folds 2 --train-n 16 --model mlp --out "$FITS/head_fold2_mlp.json"
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$VN16" "$VN64" --folds 2 --train-n 16 --concat-layers 12 20 24 --out "$FITS/head_fold2_concat_logistic.json"
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$VN16" "$VN64" --folds 2 --train-n 16 --concat-layers 12 20 24 --model mlp --out "$FITS/head_fold2_concat_mlp.json" ;;
  *) echo "unknown PART $PART"; exit 2;;
esac
