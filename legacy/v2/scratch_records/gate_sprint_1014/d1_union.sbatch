#!/usr/bin/env bash
#SBATCH --job-name=gs_D1_union
#SBATCH --partition=l40s-shared
#SBATCH --qos=4h_0g
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# Sprint D1 (2026-10-14): does one threshold cross datasets once the labels are pooled?
#   PART=union : 5-fold by group on VNBench planted N16 + HERBench native isolated N16 + MMReD N8/N16 train (fenced_qfirst)
#                + leave-one-dataset-out transfers (train on two, test on the third)
#   PART=indomain : the same 5-fold on each dataset alone (same seed, same code) = the reference rows
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
VN16=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/native_mp151200/planted_N16/fenced_qfirst/20261011_100157_175646
HER16=outputs/scaleup/herbench/qwen2.5-vl-7b/s2_gate/native/isolated_N16/fenced_qfirst/20260930_001155_165161
MM8=outputs/diag/gate/N8_train/fenced_qfirst/20260922_153218_156692
MM16=outputs/diag/gate/N16_train/fenced_qfirst/20260922_155747_156696
FITS=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/fits
case "${PART:-union}" in
  union)
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$VN16" "$HER16" "$MM8" "$MM16" --folds 5 --group-by group --out "$FITS/union_5fold.json"
    run_logged "$FITS" python -u experiments/gate_fit.py --train-runs "$VN16" "$HER16" --test-runs "$MM8" "$MM16" --out "$FITS/lodo_vn-her_to_mmred.json"
    run_logged "$FITS" python -u experiments/gate_fit.py --train-runs "$VN16" "$MM8" "$MM16" --test-runs "$HER16" --out "$FITS/lodo_vn-mmred_to_her.json"
    run_logged "$FITS" python -u experiments/gate_fit.py --train-runs "$HER16" "$MM8" "$MM16" --test-runs "$VN16" --out "$FITS/lodo_her-mmred_to_vn.json" ;;
  indomain)
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$VN16" --folds 5 --group-by group --out "$FITS/indomain_vn16_5fold.json"
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$HER16" --folds 5 --group-by group --out "$FITS/indomain_her16_5fold.json"
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$MM8" "$MM16" --folds 5 --group-by group --out "$FITS/indomain_mmred8-16_5fold.json" ;;
  *) echo "unknown PART $PART"; exit 2;;
esac
