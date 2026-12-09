#!/usr/bin/env bash
# What is running right now, and where to look: one block per job of this user in the queue.
#   bash sbatch/mechanism/status.sh            every job
#   bash sbatch/mechanism/status.sh 346584     one job
# Per job: the wrapper that was submitted, the cell file it reads (chain jobs), the step it is on with the python
# command of that step, the log to tail and the newest run dir. Everything is read live from squeue and the job's
# log, so it cannot go stale; a job that left the queue is in `sacct` and outputs/mechanism/STATE.md.
# Runs on the login node (squeue + grep on a few log files).
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
CELLS=sbatch/mechanism/cells
LINE_WIDTH=150                        # the progress line is cut here: tqdm bars are long

cell_file_of() {                      # log, job name, the tree the job runs from -> the cell file, or nothing
  local log="$1" name="$2" tree="$3" recorded
  recorded="$(grep -m1 -o 'COMMANDS=[^ ]*' "$log" 2>/dev/null | cut -d= -f2)"
  if [ -n "$recorded" ]; then echo "$recorded"; return; fi
  # jobs submitted before the wrapper printed COMMANDS: the job is named after its cell file, plus _seq64 / _N128
  if [ -f "$CELLS/$name.txt" ]; then echo "$CELLS/$name.txt"; return; fi
  if [ -f "$CELLS/${name%_*}.txt" ]; then echo "$CELLS/${name%_*}.txt (guessed from the job name)"; return; fi
  if [ -f "$tree/$CELLS/$name.txt" ]; then echo "${tree#"$REPO"/}/$CELLS/$name.txt"; fi
}

last_line_of() {                      # the newest non-empty line of a log; progress bars end in \r, not \n
  tail -c 4000 "$1" 2>/dev/null | tr '\r' '\n' | grep -v '^[[:space:]]*$' | tail -1 | cut -c1-"$LINE_WIDTH"
}

describe() {                          # one squeue row: id|name|state|elapsed|limit|node|script|reason
  local id name state elapsed limit node script reason log tree step command root run_dir cell
  IFS='|' read -r id name state elapsed limit node script reason <<< "$1"
  log="logs/$name-$id.out"
  tree="$(dirname "$(dirname "$(dirname "$script")")")"
  echo "== $id  $name  $state  $elapsed of $limit  ${node:-($reason)}"
  echo "   wrapper   ${script#"$REPO"/}"
  if [ "$tree" != "$REPO" ] && [ "$(basename "$script")" = "chain.sbatch" ]; then
    echo "   code      ${tree#"$REPO"/}   (a draft tree, not the committed code)"
  fi
  if [ ! -f "$log" ]; then echo "   log       $log (not written yet)"; return; fi
  echo "   log       tail -f $log"
  [ -f "logs/$name-$id.side.out" ] && echo "   side log  tail -f logs/$name-$id.side.out   (CPU task riding on the job)"
  if [ "$(basename "$script")" = "chain.sbatch" ]; then
    cell="$(cell_file_of "$log" "$name" "$tree")"
    step="$(grep -E '^=== [0-9]+/[0-9]+' "$log" | tail -1 | tr -d '= ')"
    command="$(grep -F '[run_logged] cmd:' "$log" | tail -1 | sed 's/.*cmd: python -u //' | cut -c1-"$LINE_WIDTH")"
    root="$(grep -F '[run_logged] output_root=' "$log" | tail -1 | sed 's/.*output_root=//')"
    echo "   cell file ${cell:-unknown}"
    echo "   step      ${step:-not started}   ($(grep -c -E '^--- [0-9]+/[0-9]+ .*: ok' "$log") finished in this job," \
         "$(grep -c -F '[run_chain] skipped:' "$log") skipped as done by an earlier job," \
         "$(grep -c -E '^--- .*FAILED' "$log") failed)"
    echo "   command   ${command:-none yet} ..."
    if [ -n "$root" ]; then
      run_dir="$(ls -dt "$root"/2* 2>/dev/null | head -1)"
      echo "   run dir   ${run_dir:-$root (no run dir yet)}"
    fi
  fi
  echo "   now       $(last_line_of "$log")"
}

ROWS="$(squeue -u "$USER" -h ${1:+-j "$1"} -o '%i|%j|%T|%M|%l|%N|%o|%r')"
if [ -z "$ROWS" ]; then echo "no job of $USER in the queue"; exit 0; fi
while IFS= read -r row; do
  describe "$row"
  echo
done <<< "$ROWS"
