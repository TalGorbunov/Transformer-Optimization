#!/usr/bin/env bash
#SBATCH --job-name=gs_D4_segments
#SBATCH --partition=l40s-shared
#SBATCH --qos=4h_0g
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# Sprint D4 (2026-10-14): segmentation statistics on existing captures (label-free change points on the block states).
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
S=outputs/_scratch/gate_sprint_1014/segment_stats.py
VN64=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/native_mp151200/planted_N64/fenced_qfirst/20261011_103106_175646
VN16=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/native_mp151200/planted_N16/fenced_qfirst/20261011_100157_175646
HER64=outputs/scaleup/herbench/qwen2.5-vl-7b/s2_gate/native_mp1003520/uniform_N64/fenced_qfirst_pool_judge/20260930_110659_165371
OUT=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/segments
run_logged "$OUT" python -u "$S" --capture "$VN64" --features slot --layers 12 20 24 --z 1 2 3 --cap 4 8 --out "$OUT/vnbench_planted_N64_slot.md"
run_logged "$OUT" python -u "$S" --capture "$VN16" --features slot --layers 12 20 24 --z 1 2 3 --cap 4 8 --out "$OUT/vnbench_planted_N16_slot.md"
run_logged "$OUT" python -u "$S" --capture "$HER64" --features slot --layers 12 20 24 --z 1 2 3 --cap 4 8 --out "$OUT/herbench_uniform_N64_slot.md"
run_logged "$OUT" python -u "$S" --capture "$HER64" --features pool --layers 12 20 24 --z 1 2 3 --cap 4 8 --out "$OUT/herbench_uniform_N64_pool.md"
