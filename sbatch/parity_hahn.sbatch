#!/usr/bin/env bash
#SBATCH --job-name=parity_hahn
#SBATCH --partition=a100-public
#SBATCH --qos=12h_4g
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%j.out
# The restructure's A/B proof for R11 (outputs/restructure/CAMPAIGN_BRIEF.md): experiments/probe_hahn.py of the
# frozen copy (side A, legacy/v3: the pair builders in _diag_common, the Qwen-named loader) and of the tree under
# test (side B: DatasetSpec.flip_pair, the backbone seam) with the same flags, one after the other in ONE job on
# ONE GPU, then sbatch/lib/hahn_diff.py: the three csv files equal byte for byte, or every median inside its
# replay floor.
# Cell: MMReD seq_len_8 test, the three legacy qtypes, LIMIT pairs each, all four arms, 12 pairs with controls
#   (anchors at L20, N = 8..128: plain alpha 0.43-0.47, question-first 0.77, gated 0.02; jobs 156697-156699).
# Knobs (env; no commas): SIDE_A (legacy/v3)  SIDE_B (.)  LIMIT (30 pairs per qtype)  SPLIT (seq_len_8_test)  OUT_BASE
#   SIDE (common.sh): a CPU command line run on the job's spare cores, e.g. the CPU suite of the tree under test
# Submit:
#   SLURM_SUBMIT_DIR=$PWD DRY_RUN=1 STAGE=0 bash sbatch/parity_hahn.sbatch
#   sbatch --nodes=1 -p a100-public --qos=12h_4g --time=02:00:00 sbatch/parity_hahn.sbatch
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_$$"       # the official renderer imports matplotlib: no font-cache lock on NFS
SIDE_A="${SIDE_A:-legacy/v3}"; SIDE_B="${SIDE_B:-.}"
SPLIT="${SPLIT:-seq_len_8_test}"; CONFIG="${SPLIT%_*}"; SPLITNAME="${SPLIT##*_}"
OUT_BASE="${OUT_BASE:-outputs/restructure/parity_hahn/$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}}"
stage_split "$SPLIT"
start_side
ARGS=(--data-root "$DATA_ROOT" --config "$CONFIG" --split "$SPLITNAME"
      --qtypes steps_in_room char_at_frame n_char_at_frame --limit "${LIMIT:-30}" --controls 12
      --arms plain qfirst fenced gated --hs-layers 16 20 28)
for SIDE in A B; do
  if [ "$SIDE" = A ]; then CODE="$SIDE_A"; else CODE="$SIDE_B"; fi
  run_logged "$OUT_BASE/$SIDE" python -u "$CODE/experiments/probe_hahn.py" "${ARGS[@]}" --output "$OUT_BASE/$SIDE"
done
[ "${DRY_RUN:-0}" = "1" ] && exit 0
python sbatch/lib/hahn_diff.py --cell "mmred $SPLIT flip probe" --a "$OUT_BASE/A" --b "$OUT_BASE/B" \
    | tee "$OUT_BASE/PARITY.md"
PARITY_STATUS="${PIPESTATUS[0]}"
finish_side
exit "$PARITY_STATUS"
