#!/usr/bin/env bash
#SBATCH --job-name=gs_F6_siglip
#SBATCH --partition=l40s-shared
#SBATCH --qos=24h_1g
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# Sprint F6 (2026-10-14): vision-side event units. SigLIP embeddings of the D4/F5 frames, then the same change-point
# statistics as D4 (segment_stats.py), so the LM-state rule and a vision-side rule are compared on identical labels.
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
E=outputs/_scratch/gate_sprint_1014/siglip_embed.py
S=outputs/_scratch/gate_sprint_1014/segment_stats.py
BASE=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/segments/siglip
run_logged "$BASE/vnbench_planted_N64" python -u "$E" --dataset vnbench --protocol planted --n-frames 64 --limit 100000 --out "$BASE/vnbench_planted_N64"
run_logged "$BASE/herbench_uniform_N256" python -u "$E" --dataset herbench --protocol uniform --n-frames 256 --qtypes TSO SVA --limit 100 --out "$BASE/herbench_uniform_N256"
run_logged "$BASE/herbench_uniform_N64" python -u "$E" --dataset herbench --protocol uniform --n-frames 64 --limit 50 --out "$BASE/herbench_uniform_N64"
for name in vnbench_planted_N64 herbench_uniform_N256 herbench_uniform_N64; do
  RUN=$(ls -d "$BASE/$name"/2*/ | tail -1)
  run_logged "$BASE" python -u "$S" --capture "$RUN" --features slot --layers 0 --z 1 2 3 --cap 4 8 16 --out "$BASE/${name}_siglip.md"
done
