#!/usr/bin/env bash
# Week-1 cell 3, CPU part: fits on the planted N=16 (+64) fenced_qfirst captures (job 175646), then the two
# fold gates for the leakage-free gated ladder. Run from the repo root once the capture job is COMPLETED.
set -euo pipefail
cd /home/tal.gorbunov/projects/Transformer-Optimization
source .venv/bin/activate
B=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate; F=$B/fits; mkdir -p "$F"
N16=$(ls -d $B/native_mp151200/planted_N16/fenced_qfirst/2*/ | tail -1)
N64=$(ls -d $B/native_mp151200/planted_N64/fenced_qfirst/2*/ | tail -1)
echo "N16=$N16"; echo "N64=$N64"
echo "== leave-one-task-out (N=16)"
python experiments/gate_fit.py --runs "$N16" --leave-one-task-out --out "$F/loto_N16.json"
echo "== 2-fold by haystack, train N=16 only, test every N"
python experiments/gate_fit.py --runs "$N16" "$N64" --folds 2 --group-by group --train-n 16 --out "$F/fold2_trainN16.json"
echo "== transfer N16 -> N64 (held-out by N, same videos)"
python experiments/gate_fit.py --train-runs "$N16" --test-runs "$N64" --out "$F/transfer_N16_to_N64.json"
for fit in A B; do
  echo "== save gate L20 fitted on haystack fold $fit"
  python experiments/gate_fit.py --runs "$N16" --save-gate "$F/gate_L20_fit$fit.npz" --save-layer 20 \
      --train-groups-file sbatch/lib/splits/vnbench_haystacks_$fit.txt --out "$F/heldout_fit$fit.json" | tail -2
done
ls -la "$F"
