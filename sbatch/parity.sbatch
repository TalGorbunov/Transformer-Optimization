#!/usr/bin/env bash
#SBATCH --job-name=parity
#SBATCH --partition=a100-public
#SBATCH --nodes=1
#SBATCH --qos=12h_4g
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%j.out
# The restructure's A/B proof (outputs/restructure/CAMPAIGN_BRIEF.md, R3 and R7): experiments/evaluate.py of the
# frozen copy (side A, legacy/v3) and of the repo root (side B) on the same qids, one after the other in ONE job on
# ONE GPU, then sbatch/lib/parity_diff.py on (qid, raw, pred, kept). Stored anchors cannot be matched row for row
# (bf16 drift across GPU types), so they are an aggregate check only: side A against the stored run's interval.
# Cells (CELLS, space-separated; default all four):
#   mmred_plain     MMReD seq_len_8 test, --arm plain, 200 qids                 anchor 0.515 (job 156676, a100)
#   vnbench_oracle  VNBench planted N=64, two-pass oracle, 150 fold-A qids       anchor 0.877 (job 177353)
#   vnbench_gated   VNBench planted N=64, two-pass gate_L20_fitB, same 150 qids  anchor 0.866 (job 177259, a100)
#   mmred_gated     MMReD seq_len_8 test, two-pass gate_L20_seq16train, 200 qids anchor 0.56  (job 231609, a100)
# Knobs (env; no commas): CELLS  SIDE_A (legacy/v3)  SIDE_B (.)  OUT_BASE  LIMIT (smoke: rows per cell)
# Run on the GPU type of the stored anchors (a100-public). Submit:
#   SLURM_SUBMIT_DIR=$PWD DRY_RUN=1 STAGE=0 bash sbatch/parity.sbatch
#   sbatch --nodes=1 -p a100-public --qos=12h_4g --time=04:00:00 sbatch/parity.sbatch
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
SIDE_A="${SIDE_A:-legacy/v3}"; SIDE_B="${SIDE_B:-.}"
OUT_BASE="${OUT_BASE:-outputs/restructure/parity/$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}}"
read -r -a CELL_LIST <<< "${CELLS:-mmred_plain vnbench_oracle vnbench_gated mmred_gated}"
VN=outputs/scaleup/vnbench/qwen2.5-vl-7b
MM=outputs/scaleup/mmred/qwen2.5-vl-7b
QIDS_MMRED=sbatch/lib/splits/qids_parity_mmred_seq8.txt
QIDS_VNBENCH=sbatch/lib/splits/qids_parity_vnbench_foldA.txt
VN_ARGS=(--dataset vnbench --data-root "$(dataset_root vnbench)" --protocol planted --n-frames 64 --split test
         --arm gated --fast --two-pass --max-pixels 151200 --max-new-tokens 8 --max-seq-tokens 60000
         --qids-file "$QIDS_VNBENCH")
mkdir -p "$OUT_BASE"
status=0
for CELL in "${CELL_LIST[@]}"; do
  case "$CELL" in
    mmred_plain)
      stage_split seq_len_8_test
      ARGS=(--dataset mmred --data-root "$DATA_ROOT" --config seq_len_8 --split test --arm plain --qids-file "$QIDS_MMRED")
      STORED="outputs/port/evaluate/seq_len_8_test/20260922_151900_156676/20260922_151917_faithful/eval.csv" ;;
    vnbench_oracle)
      ARGS=("${VN_ARGS[@]}")
      STORED="$VN/s4_method/native_mp151200/planted_N64/twopass_oracle/20261012_001808_faithful_fast_mp151200_twopass/eval.csv" ;;
    vnbench_gated)
      ARGS=("${VN_ARGS[@]}" --gate-npz "$VN/s2_gate/fits/gate_L20_fitB.npz")
      STORED="$VN/s4_method/native_mp151200/planted_N64/twopass_foldA/20261012_000829_faithful_fast_mp151200_twopass/eval.csv" ;;
    mmred_gated)
      stage_split seq_len_8_test
      ARGS=(--dataset mmred --data-root "$DATA_ROOT" --config seq_len_8 --split test --arm gated --fast --two-pass
            --max-seq-tokens 60000 --gate-npz "$MM/s2_gate/fits/gate_L20_seq16train.npz" --qids-file "$QIDS_MMRED")
      STORED="$MM/s4_method/seq_len_8_test/twopass_L20seq16/20261017_193955_faithful_fast_twopass/eval.csv" ;;
    *) echo "unknown cell $CELL"; exit 2 ;;
  esac
  for SIDE in A B; do
    if [ "$SIDE" = A ]; then CODE="$SIDE_A"; else CODE="$SIDE_B"; fi
    run_logged "$OUT_BASE/$CELL/$SIDE" python -u "$CODE/experiments/evaluate.py" "${ARGS[@]}" \
        ${LIMIT:+--limit "$LIMIT"} --output "$OUT_BASE/$CELL/$SIDE"
  done
  if [ "${DRY_RUN:-0}" != "1" ]; then
    python sbatch/lib/parity_diff.py --cell "$CELL" --a "$OUT_BASE/$CELL/A" --b "$OUT_BASE/$CELL/B" --stored "$STORED" \
        | tee -a "$OUT_BASE/PARITY.md" || status=1
  fi
done
echo "PARITY $([ "$status" = 0 ] && echo IDENTICAL || echo DIFFERS)  cells: ${CELL_LIST[*]}  report: $OUT_BASE/PARITY.md" | tee -a "$OUT_BASE/PARITY.md"
exit "$status"
