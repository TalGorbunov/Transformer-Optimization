#!/usr/bin/env bash
#SBATCH --job-name=c1_gates
#SBATCH --partition=cpu-amd
#SBATCH --qos=4h_0g
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# MECHANISM cell C1 (CPU): the held-out gates behind the G rows. For every seed, experiments/gate_folds.py deals the
# groups of the TRAINING capture into FOLDS folds, and experiments/gate_fit.py --save-gate fits one L20 gate per
# fold on the groups of the other folds -> <OUT_BASE>/c1/gates/<NAME>/seed<s>/fold<f>.npz (+ fold<f>_train_groups.txt),
# the directory experiments/select_frames.py gate --folds-dir reads. A fold whose gate exists is skipped, so a
# resubmit continues. gate_fit.py also prints its pooled held-out fit per captured layer before saving (not used here).
# Knobs (env; lists space-separated; NO commas): CAPTURE (required: the gate_capture run dir the gates train on)
#   NAME (required: vnbench | mmred, the output subdirectory)  SEEDS ("0 1 2")  FOLDS (5)
#   FOLD_LIST (the folds whose gates are fitted; default all; MMReD reads its test split, so one 4/5 gate per seed is
#   enough: FOLD_LIST=0)  LAYER (20)  OUT_BASE (outputs/mechanism)
# Cost: VNBench N=16 capture (21,600 frames, 3 layers) ~1 min per gate; MMReD seq16 train capture (19,200 frames,
#   28 layers, 15 GB resident) ~25 min per gate (job 231587).
# Submit:
#   SLURM_SUBMIT_DIR=$PWD DRY_RUN=1 CAPTURE=<run dir> NAME=vnbench bash sbatch/mechanism/c1_gates.sbatch
#   sbatch --nodes=1 --export=ALL,NAME=vnbench,CAPTURE=<run dir> sbatch/mechanism/c1_gates.sbatch
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
CAPTURE="${CAPTURE:?CAPTURE=<gate_capture run dir> is required}"
NAME="${NAME:?NAME=vnbench|mmred is required}"
FOLDS="${FOLDS:-5}"; LAYER="${LAYER:-20}"
read -r -a SEED_ARRAY <<< "${SEEDS:-0 1 2}"
read -r -a FOLD_ARRAY <<< "${FOLD_LIST:-$(seq -s ' ' 0 $((FOLDS - 1)))}"
for seed in "${SEED_ARRAY[@]}"; do
  OUT="${OUT_BASE:-outputs/mechanism}/c1/gates/${NAME}/seed${seed}"
  if [ ! -f "$OUT/fold0_train_groups.txt" ]; then
    run_logged "$OUT" python -u experiments/gate_folds.py --capture "$CAPTURE" --folds "$FOLDS" --seed "$seed" --output "$OUT"
  fi
  for fold in "${FOLD_ARRAY[@]}"; do
    if [ -f "$OUT/fold${fold}.npz" ]; then echo "[c1_gates] $OUT/fold${fold}.npz exists"; continue; fi
    run_logged "$OUT" python -u experiments/gate_fit.py --runs "$CAPTURE" --save-gate "$OUT/fold${fold}.npz" \
        --save-layer "$LAYER" --train-groups-file "$OUT/fold${fold}_train_groups.txt" --out "$OUT/fit_fold${fold}.json"
  done
done
