#!/usr/bin/env bash
#SBATCH --job-name=attn_reference
#SBATCH --partition=a100-public
#SBATCH --qos=12h_4g
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%j.out
# The direct check behind restructure step R10 (outputs/restructure/STATE.md, 2026-12-09): the A/B of
# sbatch/parity_attention.sbatch left the legacy reading and core.attention's reading apart in two heads of L27.
# sbatch/lib/attention_reference.py reads the same rows four ways in ONE forward each (legacy, core.attention, the
# eager formula, and the sdpa kernel itself through indicator values), then
# sbatch/lib/attention_reference_summary.py applies the rule: core.attention is accepted when, on the values where the
# two readings differ by more than TOLERANCE, it is at least as close to the kernel as the legacy reading.
# Cell: the A/B's (VNBench planted N=64, plain arm, LIMIT rows per task at 151,200 px). Runs on the tree before R10.
# Knobs (env; no commas): LIMIT (20 rows per task)  N (64)  TOLERANCE (2e-3)  OUT_BASE
# Submit:
#   SLURM_SUBMIT_DIR=$PWD DRY_RUN=1 bash sbatch/parity_attention_reference.sbatch
#   sbatch --nodes=1 -p a100-public --qos=12h_4g --time=01:30:00 sbatch/parity_attention_reference.sbatch
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
OUT_BASE="${OUT_BASE:-outputs/restructure/attention_reference/$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}}"
run_logged "$OUT_BASE" python -u sbatch/lib/attention_reference.py --dataset vnbench \
    --data-root "$(dataset_root vnbench)" \
    --protocol planted --n-frames "${N:-64}" --max-pixels 151200 --limit "${LIMIT:-20}" --output "$OUT_BASE"
[ "${DRY_RUN:-0}" = "1" ] && exit 0
RUN_DIR="$(ls -d "$OUT_BASE"/*/ | head -1)"
python sbatch/lib/attention_reference_summary.py --cell "vnbench planted N=${N:-64} plain" --run "${RUN_DIR%/}" \
    --tolerance "${TOLERANCE:-2e-3}" | tee "$OUT_BASE/REFERENCE.md"
exit "${PIPESTATUS[0]}"
