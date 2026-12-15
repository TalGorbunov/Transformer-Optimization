#!/usr/bin/env bash
# DIAG collection: the D1 CPU fits over the flip-ladder run dirs under outputs/diag/hahn/, the D4 gate fits over the
# captures under outputs/diag/gate/, then the figures that have inputs (F1 / F4 from alpha.json, F10 from margins.json).
# Idempotent; safe on the login node (seconds). The D2 / D3 photograph fits run only from legacy/v2.
#   bash experiments/diag_analyze.sh            # fits + figures
#   bash experiments/diag_analyze.sh fits       # fits only
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
F=outputs/diag/fits; mkdir -p "$F"
py() { python -u experiments/diag_fit.py "$@"; }
echo "== alpha + margins (D1 flip ladders)"
py alpha    --runs 'outputs/diag/hahn/*/N*/2*' --out $F/alpha.json || true
py margins  --runs 'outputs/diag/hahn/*/N*/2*' --out $F/margins.json || true
echo "== D4 gate fits"
if ls outputs/diag/gate/N8_train/*/2* >/dev/null 2>&1; then
  python -u experiments/gate_fit.py --runs 'outputs/diag/gate/N8_train/*/2*' 'outputs/diag/gate/N16_train/*/2*' --per-qtype --out $F/gate_d4_train.json || true
  if ls outputs/diag/gate/N32_test/*/2* >/dev/null 2>&1; then
    for ARM in fenced_qlast fenced_qfirst; do
      python -u experiments/gate_fit.py --train-runs "outputs/diag/gate/N8_train/$ARM/2*" "outputs/diag/gate/N16_train/$ARM/2*" \
        --test-runs "outputs/diag/gate/N*_test/$ARM/2*" --out $F/gate_d4_transfer_$ARM.json || true
    done
  fi
fi
[ "${1:-all}" = "fits" ] && exit 0
echo "== figures"
python -u experiments/figs/diag_fig.py all-available --fits $F --out outputs/diag/fig || true
