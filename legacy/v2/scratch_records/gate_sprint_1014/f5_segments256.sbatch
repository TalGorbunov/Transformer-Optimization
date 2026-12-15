#!/usr/bin/env bash
#SBATCH --job-name=gs_F5_segments256
#SBATCH --partition=l40s-shared
#SBATCH --qos=4h_0g
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# Sprint F5 (2026-10-14): D4's segmentation rule on the dense HERBench grid (uniform N=256, 200 rows, pool + slot features).
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
S=outputs/_scratch/gate_sprint_1014/segment_stats.py
HER256=outputs/scaleup/herbench/qwen2.5-vl-7b/s2_gate/native_mp1003520/uniform_N256/fenced_qfirst_pool_judge/20260930_110701_165373
OUT=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/segments
run_logged "$OUT" python -u "$S" --capture "$HER256" --features slot --layers 12 20 24 --z 1 2 3 --cap 4 8 16 --out "$OUT/herbench_uniform_N256_slot.md"
run_logged "$OUT" python -u "$S" --capture "$HER256" --features pool --layers 12 20 24 --z 1 2 3 --cap 4 8 16 --out "$OUT/herbench_uniform_N256_pool.md"
