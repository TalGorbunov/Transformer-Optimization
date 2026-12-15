# Shared preamble for every sbatch wrapper. Source it right after the #SBATCH headers:
#   source "$SLURM_SUBMIT_DIR/sbatch/lib/common.sh"
# Provides:
#   - repo-root cd + .venv activation + standard env exports
#   - run_logged <output_root> <cmd...>: DRY_RUN=1 support (prints the command, creates nothing), tee into
#     <output_root>/runner-<jobid>.log (logs/ must never be the only copy of stdout)
#   - dataset_root <dataset>: the data/<...> symlink a dataset is read from (the one copy of that rule in sbatch/)
#   - stage_split <split>: copy one benchmark split's tarball to the node-local NVMe ($TMPDIR) and
#     export DATA_ROOT so scripts read frames locally (per-split tarballs are written by
#     experiments/prepare_data.py next to the extracted tree). No-op if already staged.
#   - stage_video <dataset_root> [frame_set]: the same for one stored frame set of a video benchmark
#   - start_side / finish_side: the SIDE knob (a CPU command line run on a GPU job's spare cores)
# Twin: legacy/v1/slurm/lib/common.sh (minus the park-era ROOTS_INLENGTH list).

set -uo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$REPO_ROOT"
if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
fi
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"      # the model is in the cache; never block on the hub
export TORCHINDUCTOR_COMPILE_THREADS=1            # nothing here torch.compiles; torch otherwise forks a compile-worker
                                                  # pool that imports torch again over NFS and holds exit for 300 s

run_logged() {
    local out="$1"
    shift
    echo "[run_logged] output_root=$out"
    echo "[run_logged] cmd: $*"
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "[DRY_RUN] not executing"
        return 0
    fi
    mkdir -p "$out"                               # after the dry-run exit: a dry-run leaves no empty output root
    "$@" 2>&1 | tee "$out/runner-${SLURM_JOB_ID:-local}.log"
}

# dataset_root <dataset>: prints the data/<...> symlink the dataset is read from; status 2 for an unknown name.
# The source of this table is DatasetSpec.default_root (core/data); tests/test_sbatch_common.py fails when the two
# differ. It is a shell table and not `python -c`, because a python start costs minutes when /home is loaded and
# staging needs the root before any python runs.
dataset_root() {
    case "$1" in
        mmred) echo data/mmred_hf ;;
        herbench) echo data/herbench_v2 ;;
        minerva) echo data/minerva ;;
        vnbench) echo data/vnbench ;;
        vnbench4) echo data/vnbench_4try ;;
        *) echo "unknown DATASET $1" >&2
           return 2 ;;
    esac
}

# stage_split seq_len_8_train   -> $TMPDIR/mmred/images/seq_len_8_train (+ json/ next to it)
stage_split() {
    local split="$1"
    local src="${DATA_SRC:-$(dataset_root mmred)}"
    local dst="${TMPDIR:-/scratch/tmp/$UID}/mmred"
    if [ "${STAGE:-1}" != "1" ] || [ -z "${TMPDIR:-}" ]; then
        export DATA_ROOT="$src"; echo "[stage_split] not staging; DATA_ROOT=$DATA_ROOT"; return 0
    fi
    mkdir -p "$dst/images" "$dst/json"
    cp -u "$src"/json/*.json "$dst/json/" 2>/dev/null || true
    if [ ! -f "$dst/images/$split/.staged" ]; then
        local tar="$src/images/$split.tar"
        if [ -f "$tar" ]; then
            echo "[stage_split] $tar -> $dst/images/"
            tar xf "$tar" -C "$dst/images/" && touch "$dst/images/$split/.staged"
        else
            echo "[stage_split] no tarball for $split; reading from $src"; export DATA_ROOT="$src"; return 0
        fi
    fi
    export DATA_ROOT="$dst"
    echo "[stage_split] DATA_ROOT=$DATA_ROOT ($(find "$dst/images/$split" -type f | wc -l) files)"
}

# stage_video <dataset_root> [frame_set]: the video-benchmark twin of stage_split. Copies json/ and untars the two
# tarballs of ONE stored frame set (written by experiments/prepare_video.py --stage tar) onto the node's NVMe,
# exports DATA_ROOT. frame_set is the set the job reads (--frame-set; default native, the specs' default). Its
# directories follow core.data.videoqa.frame_dirs: "512" is pool/ + evidence/, every other set pool_<set>/ +
# evidence_<set>/ (pinned by tests/test_sbatch_common.py). Until 2026-12-10 this staged the "512" tarballs whatever
# the job read. STAGE=0, no TMPDIR or a missing tarball -> DATA_ROOT=<dataset_root> (read from /rg).
stage_video() {
  local src="$1" frame_set="${2:-native}" suffix="" dst
  if [ "$frame_set" != "512" ]; then
    suffix="_$frame_set"
  fi
  dst="${TMPDIR:-}/$(basename "$(readlink -f "$src")")"
  if [ "${STAGE:-1}" != "1" ] || [ -z "${TMPDIR:-}" ]; then
    export DATA_ROOT="$src"; echo "[stage_video] not staging; DATA_ROOT=$DATA_ROOT"; return 0
  fi
  mkdir -p "$dst/json"; cp "$src"/json/*.json "$dst/json/"
  local t
  for t in "pool$suffix" "evidence$suffix"; do
    if [ ! -f "$dst/$t/.staged" ]; then
      if [ -f "$src/$t.tar" ]; then
        echo "[stage_video] $src/$t.tar -> $dst/"; tar -xf "$src/$t.tar" -C "$dst" && touch "$dst/$t/.staged"
      else
        echo "[stage_video] no $src/$t.tar; DATA_ROOT=$src"; export DATA_ROOT="$src"; return 0
      fi
    fi
  done
  export DATA_ROOT="$dst"
  echo "[stage_video] DATA_ROOT=$DATA_ROOT ($(find "$dst" -name '*.jpg' | wc -l) frames)"
}

# SIDE="<command line>": CPU work (tests, gate fits; no commas) run in the background of a GPU job that runs anyway.
# Why: cpu-amd is the lowest priority tier and starves in daytime (2026-12-09: 54 jobs pending, none running), and
# CPU-only jobs are refused on every other partition. Never request a GPU only to run a side task.
# start_side before the GPU work, finish_side after it (the job waits for the side task; its exit status is logged,
# not returned). Output: logs/<job name>-<job id>.side.out. CUDA_VISIBLE_DEVICES is emptied for it.
SIDE_PID=""
start_side() {
  if [ -z "${SIDE:-}" ] || [ "${DRY_RUN:-0}" = "1" ]; then return 0; fi
  SIDE_LOG="logs/${SLURM_JOB_NAME:-job}-${SLURM_JOB_ID:-local}.side.out"
  echo "[side] -> $SIDE_LOG: $SIDE"
  CUDA_VISIBLE_DEVICES="" bash -c "$SIDE" > "$SIDE_LOG" 2>&1 &
  SIDE_PID=$!
}
finish_side() {
  if [ -z "$SIDE_PID" ]; then return 0; fi
  wait "$SIDE_PID"
  echo "[side] exit status $?; its last line: $(tail -1 "$SIDE_LOG")"
}
