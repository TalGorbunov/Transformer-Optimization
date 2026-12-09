#!/usr/bin/env bash
#SBATCH --job-name=chain
#SBATCH --partition=a100-public
#SBATCH --qos=12h_4g
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%j.out
# MECHANISM campaign (outputs/mechanism/CAMPAIGN_BRIEF.md): the commands of one cell file, one after another in ONE
# python process (sbatch/lib/run_chain.py: on a loaded /home a python start costs 5-16 minutes, and a cell is many
# short runs). The cell files live in sbatch/mechanism/cells/; each line is `experiments/<script>.py <flags>` and
# may use the variables this wrapper exports:
#   $OUT_BASE      where the cell's run dirs go (default outputs/mechanism; smokes: outputs/_scratch/mechanism_s0)
#   $MMRED_ROOT    data/mmred_hf, or the node's NVMe when MMRED_SPLITS names the splits to stage
#   $VNBENCH_ROOT  data/vnbench (read from /rg), or the NVMe copy with VNBENCH_STAGE=1
# Knobs (env; lists space-separated; NO commas): COMMANDS (required: the cell file)  REUSE_MODEL (1: load a backbone
#   once for the commands that share it; 0 = a fresh load per command)  MMRED_SPLITS ("seq_len_8_test seq_len_64_test")
#   VNBENCH_STAGE (0)  OUT_BASE  STAGE (common.sh: 0 = stage nothing, the dry-run setting)
#   SIDE  a shell command line run in the background on the job's spare cores while the chain uses the GPU, e.g.
#         CPU tests or gate fits ("VAR=x bash sbatch/tests.sbatch"; no commas). Why: cpu-amd is the lowest priority
#         tier (2026-12-09: 54 jobs pending there, none running, the oldest for five hours) and CPU-only jobs are
#         refused everywhere else. Its output goes to logs/<job name>-<job id>.side.out; the job waits for it.
#         CUDA_VISIBLE_DEVICES is emptied for it. Golden tests need the goldens' CPU family: -p a100-public.
# Submit:
#   SLURM_SUBMIT_DIR=$PWD DRY_RUN=1 STAGE=0 COMMANDS=sbatch/mechanism/cells/s0_readers.txt bash sbatch/mechanism/chain.sbatch
#   sbatch --nodes=1 -p a100-public --qos=2h_2g --time=01:30:00 \
#     --export=ALL,COMMANDS=sbatch/mechanism/cells/s0_readers.txt,OUT_BASE=outputs/_scratch/mechanism_s0 \
#     sbatch/mechanism/chain.sbatch
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
COMMANDS="${COMMANDS:?COMMANDS=<cell file under sbatch/mechanism/cells/> is required}"
export OUT_BASE="${OUT_BASE:-outputs/mechanism}"
export MMRED_ROOT=data/mmred_hf
read -r -a SPLITS <<< "${MMRED_SPLITS:-}"
STAGED_ALL=1
for split in "${SPLITS[@]}"; do
  stage_split "$split"
  [ "$DATA_ROOT" = "data/mmred_hf" ] && STAGED_ALL=0     # one split without a tarball: every split is read from /rg
done
if [ "${#SPLITS[@]}" -gt 0 ] && [ "$STAGED_ALL" = "1" ]; then MMRED_ROOT="$DATA_ROOT"; fi
STAGE="${VNBENCH_STAGE:-0}" stage_video data/vnbench
export VNBENCH_ROOT="$DATA_ROOT"
echo "[chain] MMRED_ROOT=$MMRED_ROOT VNBENCH_ROOT=$VNBENCH_ROOT OUT_BASE=$OUT_BASE"
REUSE_ARGS=(); [ "${REUSE_MODEL:-1}" = "1" ] && REUSE_ARGS=(--reuse-model)
SIDE_PID=""
if [ -n "${SIDE:-}" ] && [ "${DRY_RUN:-0}" != "1" ]; then
  SIDE_LOG="logs/${SLURM_JOB_NAME:-chain}-${SLURM_JOB_ID:-local}.side.out"
  echo "[chain] side task -> $SIDE_LOG: $SIDE"
  CUDA_VISIBLE_DEVICES="" bash -c "$SIDE" > "$SIDE_LOG" 2>&1 &
  SIDE_PID=$!
fi
python -u sbatch/lib/run_chain.py "$COMMANDS" "${REUSE_ARGS[@]}"
CHAIN_STATUS=$?
if [ -n "$SIDE_PID" ]; then
  wait "$SIDE_PID"
  echo "[chain] side task exit status $?; its last line: $(tail -1 "$SIDE_LOG")"
fi
exit "$CHAIN_STATUS"
