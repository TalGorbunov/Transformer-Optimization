#!/usr/bin/env bash
# Week-1 collection (CPU, seconds). Run from the repo root; each block is independent and idempotent.
set -uo pipefail
cd /home/tal.gorbunov/projects/Transformer-Optimization
source .venv/bin/activate
Q=outputs/scaleup/vnbench/qwen2.5-vl-7b
case "${1:-all}" in
  cell3|all)
    echo "== cell 3: model gate (both folds pooled) vs oracle vs plain"
    python experiments/curve_table.py --dataset vnbench --n-list 16 32 64 128 \
        --cells "s3_model/native_mp151200/planted_N{N}/gated_fold*" "s3_model/native_mp151200/planted_N{N}/gated_foldA" \
                "s3_model/native_mp151200/planted_N{N}/gated_foldB" "s3_oracle/native_mp151200/planted_N{N}/gated" \
                "s1_eval/native_mp151200/planted_N{N}/plain" --out $Q/s3_model/GATED_MODEL.md | grep -E "^## |^\| ALL|^\| k="
    echo "-- gate stats per cell (report.txt)"
    for d in $Q/s3_model/native_mp151200/planted_N*/gated_fold*/2*/; do echo "$d"; grep -E "^gate:|OVERALL" $d/report.txt; done
    ;;&
  cell4|all)
    for bb in gemma-3-12b internvl3.5-8b; do
      echo "== cell 4: $bb"
      python experiments/curve_table.py --dataset vnbench --backbone $bb --n-list 8 16 64 \
          --cells "s1_eval/native/planted_N{N}/plain" "s3_oracle/native/planted_N{N}/gated" --out outputs/scaleup/vnbench/$bb/CURVES.md | grep -E "^## |^\| ALL|^\| k="
      echo "-- parse_fail per cell"; grep -ho "split=[a-zA-Z0-9_]* .*parse_fail=[0-9]* ([0-9.]*)" outputs/scaleup/vnbench/$bb/s*/native/planted_N*/*/2*/report.txt | sed -E 's/ regime.*parse_fail/ parse_fail/'
    done
    ;;&
  cell5|all)
    echo "== cell 5: circular N=64"
    R=$(ls -d outputs/scaleup/vnbench4/qwen2.5-vl-7b/s1_eval/native_mp151200/uniform_N64/plain/2*/ 2>/dev/null | tail -1)
    [ -n "$R" ] && [ -f "$R/eval.csv" ] && python experiments/vnbench_circular.py "$R" --out outputs/scaleup/vnbench4/qwen2.5-vl-7b/CIRCULAR_N64.md | tail -4
    ;;
esac
