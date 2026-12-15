#!/usr/bin/env bash
#SBATCH --job-name=e1_lora
#SBATCH --partition=l40s-public,a100-public
#SBATCH --nodes=1
#SBATCH --qos=24h_1g
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%j.out
# MECHANISM extension E1, the LoRA reference row (outputs/mechanism/STATE.md, 2026-12-11): a plain-LoRA adapter of
# cell B1 re-reads stored kept sets (the scan-free two-pass read) on the official test splits. --adapter lives only
# in legacy/v2/experiments/evaluate.py, which writes eval.csv at the end of a split and cannot resume; so a
# (family, split) cell that already holds a finished run (report.txt) is skipped, and a requeued job goes on with
# what is left.
# Knobs (env; lists space-separated; no commas): ADAPTER (required: <train run dir>/adapter)  SEED (names the run
#   dir)  FAMILIES ("Or Gr O19 G19": folders of KEPT_ROOT)  NLIST ("8 16 32 64 128")
#   KEPT_ROOT (outputs/mechanism/e2_rules/kept: <family>/seq_len_<N>.csv from build_rule_kept.py)  OUTPUT_ROOT
# Rows the kept file does not name are skipped by the reader. Submit:
#   SLURM_SUBMIT_DIR=$PWD DRY_RUN=1 STAGE=0 ADAPTER=x bash sbatch/mechanism/e1_lora_reread.sbatch
#   ADAPTER=<dir> SEED=0 sbatch --qos=24h_1g --time=12:00:00 --export=ALL sbatch/mechanism/e1_lora_reread.sbatch
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
ADAPTER="${ADAPTER:?ADAPTER=<train run dir>/adapter is required}"
SEED="${SEED:-0}"
KEPT_ROOT="${KEPT_ROOT:-outputs/mechanism/e2_rules/kept}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/mechanism/e1_readers/lora_3ep/seed${SEED}}"
read -r -a FAMILY_LIST <<< "${FAMILIES:-Or Gr O19 G19}"
read -r -a NS <<< "${NLIST:-8 16 32 64 128}"
FAILED=0
for N in "${NS[@]}"; do
  SPLIT="seq_len_${N}_test"
  stage_split "$SPLIT"
  for FAMILY in "${FAMILY_LIST[@]}"; do
    KEPT="$KEPT_ROOT/$FAMILY/seq_len_${N}.csv"
    OUT="$OUTPUT_ROOT/$FAMILY/$SPLIT"
    if [ ! -f "$KEPT" ]; then
      echo "[e1_lora] missing kept file $KEPT" >&2
      exit 2
    fi
    if compgen -G "$OUT/2*/report.txt" > /dev/null; then
      echo "[e1_lora] $OUT holds a finished run: skipped"
      continue
    fi
    run_logged "$OUT" python -u legacy/v2/experiments/evaluate.py --dataset mmred \
        --data-root "$DATA_ROOT" --config "seq_len_${N}" --split test --adapter "$ADAPTER" --arm plain \
        --two-pass --kept-from "$KEPT" --output "$OUT"
    if [ "${DRY_RUN:-0}" != "1" ] && ! compgen -G "$OUT/2*/report.txt" > /dev/null; then
      echo "[e1_lora] FAILED: no finished run in $OUT"
      FAILED=$((FAILED + 1))
    fi
  done
done
echo "[e1_lora] cells failed: $FAILED"
[ "$FAILED" -eq 0 ]
