#!/usr/bin/env bash
# Week-2 collection (CPU, seconds). Run from the repo root; blocks: twopass | letters | photo | all.
set -uo pipefail
cd /home/tal.gorbunov/projects/Transformer-Optimization
source .venv/bin/activate
Q=outputs/scaleup/vnbench/qwen2.5-vl-7b
case "${1:-all}" in
  twopass|all)
    echo "== item 1: two-pass (fitted gate, both folds pooled) vs two-pass oracle vs E vs plain vs fenced gated"
    python experiments/curve_table.py --dataset vnbench --n-list 8 16 32 64 128 \
        --cells "s4_method/native_mp151200/planted_N{N}/twopass_fold*" "s4_method/native_mp151200/planted_N{N}/twopass_oracle" \
                "s1_eval/native_mp151200/planted_N{N}/plain" "s3_model/native_mp151200/planted_N{N}/gated_fold*" \
                "s3_oracle/native_mp151200/planted_N{N}/gated" --out $Q/s4_method/TWOPASS.md | grep -E "^## |^\| ALL|^\| k="
    echo "-- gate stats per two-pass cell"
    for d in $Q/s4_method/native_mp151200/planted_N*/twopass_fold*/2*/; do echo "$d"; grep -E "gate:|OVERALL" $d/report.txt; done
    ;;&
  letters|all)
    echo "== item 3: letter readout — Qwen agreement (plain N=8/16 letters vs generated) and InternVL ladders"
    python experiments/curve_table.py --dataset vnbench --n-list 8 16 --cells "s1_eval/native_mp151200/planted_N{N}/plain" \
        "s1_eval/native_mp151200/planted_N{N}/plain_letters" --out $Q/s1_eval/LETTERS_AGREEMENT.md | grep -E "^## |^\| ALL"
    python experiments/curve_table.py --dataset vnbench --backbone internvl3.5-8b --n-list 8 16 64 \
        --cells "s1_eval/native/planted_N{N}/plain_letters" "s3_oracle/native/planted_N{N}/gated_letters" \
                "s1_eval/native/planted_N{N}/plain" "s3_oracle/native/planted_N{N}/gated" \
        --out outputs/scaleup/vnbench/internvl3.5-8b/CURVES_LETTERS.md | grep -E "^## |^\| ALL|^\| k="
    ;;&
  photo|all)
    echo "== item 2: attention photograph reports"
    for d in $Q/s5_photo/native_mp151200/planted_N*/*/2*/; do echo "$d"; grep -E "ATTN PHOTO|first-token" $d/report.txt | cut -c1-160; done
    ;;
esac
