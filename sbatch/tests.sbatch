#!/usr/bin/env bash
#SBATCH --job-name=tests
#SBATCH --partition=cpu-amd
#SBATCH --nodes=1
#SBATCH --qos=4h_0g
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# Every CPU test file (tests/test_*.py), one after another; the last line says how many passed.
# The login node kills python processes that load several processors (exit 137, 2026-09-24): run the suite here.
# Wall: 15 minutes on a quiet /home, up to 3 h when it is loaded (2026-12). Golden tests compare bytes and need the
# goldens' CPU family (EPYC 7742 = the a100 nodes): --exclude=n322 here, or ride on an a100 job as its SIDE task.
# Knobs: TESTS (space-separated file stems, default all)
#        ONE_PROCESS=1  all files in one interpreter (sbatch/lib/run_tests.py): torch + transformers are imported once,
#                       which is most of the wall time when /home is loaded; the per-file mode stays the reference
#        REPO_ROOT      (common.sh) the tree whose tests/ run; default = the submit dir
source "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/common.sh"
if [ -n "${TESTS:-}" ]; then read -r -a T <<< "$TESTS"; else T=(); for f in tests/test_*.py; do T+=("$(basename "$f" .py)"); done; fi
if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[DRY_RUN] not executing: ${#T[@]} test files (ONE_PROCESS=${ONE_PROCESS:-0}): ${T[*]}"
  exit 0
fi
if [ "${ONE_PROCESS:-0}" = "1" ]; then
  python -u "${SLURM_SUBMIT_DIR:-.}/sbatch/lib/run_tests.py" "${T[@]}"
  exit $?
fi
ok=0; bad=()
for t in "${T[@]}"; do
  echo "=== $t"
  python -u "tests/$t.py" 2>&1 | grep -v "NVML\|warnings.warn" > "${TMPDIR:-/tmp}/test_$t.log"
  tail -40 "${TMPDIR:-/tmp}/test_$t.log"
  if grep -q "^ALL OK\|^ok$" "${TMPDIR:-/tmp}/test_$t.log"; then ok=$((ok+1)); else bad+=("$t"); fi
done
echo "TESTS PASSED $ok/${#T[@]}  FAILED: ${bad[*]:-none}"
