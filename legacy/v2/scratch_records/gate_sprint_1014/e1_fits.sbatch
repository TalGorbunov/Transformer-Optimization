#!/usr/bin/env bash
#SBATCH --job-name=gs_E1_fits
#SBATCH --partition=l40s-shared
#SBATCH --qos=4h_0g
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# Sprint E1 (2026-10-14): the CPU fits behind the capture cells. RUN = the capture run dir (explicit, never a glob:
# the 28-layer capture shares its cell directory with the week-1 three-layer capture).
#   PART=layers  : A1, 2-fold by haystack on the 28-layer N=16 capture -> per-layer acc / AUC (the gate-layer sweep)
#   PART=qlast   : A2, 2-fold by haystack on the fenced_qlast N=16 capture (the question-blind control) + LOTO
#   PART=minerva : A3, 5-fold by video on the MINERVA planted N=16 capture, per qtype (the relational row) + LOTO
#   PART=3b      : B1, 2-fold by haystack on the 36-layer 3B capture -> per-layer sweep; LOTO at every layer
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
FITS_VN=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/fits

resolve_run() {   # $1 = cell dir, $2 = number of captured layers: the newest finished capture of that shape (dependency jobs)
  python3 - "$1" "$2" <<'PY'
import glob, json, os, sys
cell, n_layers = sys.argv[1], int(sys.argv[2])
dirs = sorted(d for d in glob.glob(os.path.join(cell, "2*")) if os.path.exists(os.path.join(d, "capture.npz")))
for d in reversed(dirs):
    if len(json.load(open(os.path.join(d, "config.json"))).get("hs_layers") or []) == n_layers:
        print(d)
        break
PY
}
if [ -z "${RUN:-}" ]; then
  case "${PART:?PART is required}" in
    layers)  RUN=$(resolve_run outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/native_mp151200/planted_N16/fenced_qfirst 28);;
    qlast)   RUN=$(resolve_run outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/native_mp151200/planted_N16/fenced_qlast 3);;
    minerva) RUN=$(resolve_run outputs/scaleup/minerva/qwen2.5-vl-7b/s2_gate/native/planted_N16/fenced_qfirst 3);;
    3b)      RUN=$(resolve_run outputs/scaleup/vnbench/qwen2.5-vl-3b/s2_gate/native_mp151200/planted_N16/fenced_qfirst 36);;
  esac
fi
: "${RUN:?no finished capture found for PART=$PART (RUN=<capture run dir> overrides)}"
echo "[e1] PART=$PART RUN=$RUN"
case "${PART:?PART is required}" in
  layers)
    run_logged "$FITS_VN" python -u experiments/gate_fit.py --runs "$RUN" --folds 2 --group-by group --out "$FITS_VN/layers28_fold2_N16.json" ;;
  qlast)
    run_logged "$FITS_VN" python -u experiments/gate_fit.py --runs "$RUN" --folds 2 --group-by group --out "$FITS_VN/qlast_control_fold2_N16.json"
    run_logged "$FITS_VN" python -u experiments/gate_fit.py --runs "$RUN" --leave-one-task-out --out "$FITS_VN/qlast_control_loto_N16.json" ;;
  minerva)
    FITS=outputs/scaleup/minerva/qwen2.5-vl-7b/s2_fit
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$RUN" --folds 5 --group-by group --out "$FITS/planted_N16_5fold.json"
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$RUN" --leave-one-task-out --out "$FITS/planted_N16_loto.json"
    VN16=outputs/scaleup/vnbench/qwen2.5-vl-7b/s2_gate/native_mp151200/planted_N16/fenced_qfirst/20261011_100157_175646
    run_logged "$FITS" python -u experiments/gate_fit.py --train-runs "$VN16" --test-runs "$RUN" --out "$FITS/vnbench_to_minerva.json" ;;
  3b)
    FITS=outputs/scaleup/vnbench/qwen2.5-vl-3b/s2_gate/fits
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$RUN" --folds 2 --group-by group --out "$FITS/layers36_fold2_N16.json"
    run_logged "$FITS" python -u experiments/gate_fit.py --runs "$RUN" --leave-one-task-out --out "$FITS/layers36_loto_N16.json" ;;
  *) echo "unknown PART $PART"; exit 2;;
esac
