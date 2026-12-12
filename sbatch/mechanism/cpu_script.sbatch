#!/usr/bin/env bash
#SBATCH --job-name=cpu_script
#SBATCH --partition=cpu-amd
#SBATCH --qos=4h_0g
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# MECHANISM campaign (CPU): one analysis script over stored run dirs, off the login node. For prototypes that live
# beside their outputs (outputs/mechanism/<cell>/...) and for experiments/ scripts that need no GPU.
# Knobs (env; NO commas): SCRIPT (required: the python file)  ARGS (its flags, space-separated)
#   OUTPUT (required: the directory the log is tee'd into; pass the script its own --output inside ARGS)
# Submit:
#   SLURM_SUBMIT_DIR=$PWD DRY_RUN=1 SCRIPT=<file.py> ARGS="--flag value" OUTPUT=<dir> \
#     bash sbatch/mechanism/cpu_script.sbatch
#   SCRIPT=<file.py> ARGS="..." OUTPUT=<dir> sbatch --nodes=1 --export=ALL sbatch/mechanism/cpu_script.sbatch
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
SCRIPT="${SCRIPT:?SCRIPT=<python file> is required}"
OUTPUT="${OUTPUT:?OUTPUT=<directory for the log> is required}"
if [ ! -f "$SCRIPT" ]; then
  echo "[cpu_script] no such file: $SCRIPT" >&2
  exit 2
fi
read -r -a SCRIPT_ARGS <<< "${ARGS:-}"
run_logged "$OUTPUT" python -u "$SCRIPT" "${SCRIPT_ARGS[@]}"
