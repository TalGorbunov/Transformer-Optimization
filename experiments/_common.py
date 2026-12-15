"""The harness every experiment script shares: the dataset / backbone / row flags, how they resolve to a split and to
rows, how the model is loaded, and the run dir with its config.json.

Before 2026-12 (restructure step R6) evaluate.py, gate_capture.py and probe_attention.py each carried their own copy
of these blocks and asked the dataset for its identity by name; the dataset's answers now live on the spec
(core.data.base.DatasetSpec.resolve_split / skips_rows / with_frame_set). Frozen originals: legacy/v3/experiments/.

  flags       add_data_args, add_model_args, add_row_args, add_output_args
  resolve     resolve_data(args) -> DataSelection, resolve_backbone(args), check_qtypes
  rows        select_rows (the four row budgets of evaluate.py), rows_of_qtype, read_qids, rows_per_stratum (the
              probes' quota per stratum)
  model       load_model
  run dir     open_run_dir (a new dir, or --resume RUN_DIR after checking its config.json), new_run_dir, job_tag,
              write_config (adds the git commit of the code), RowWriter (a csv that survives a walltime kill)

Pinned by tests/test_common.py and, end to end, by the run-dir goldens (tests/test_*_golden.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set, TextIO

from core.backbones import BACKBONES, DEFAULT_BACKBONE, BackboneSpec, get_backbone
from core.backbones import base as bb
from core.backbones.runtime import ModelRuntime
from core.data import DATASETS, DEFAULT_DATASET, DatasetSpec, Sample, get_dataset, stratified_order

REPO = Path(__file__).resolve().parents[1]
RUN_STAMP_FORMAT = "%Y%m%d_%H%M%S"     # the timestamp in front of every run dir (CLAUDE.md, run conventions)
CODE_DIRS = ("core", "experiments")    # what a run's numbers depend on: git_dirty looks at these
GIT_TIMEOUT_SECONDS = 60               # /home is NFS: provenance must not hang a run on a loaded server
GIT_KEYS = ("git_sha", "git_dirty")    # the keys write_config adds
RESUME_FREE_KEYS = ("resume", "output", "res_kwargs") + GIT_KEYS   # config keys a resumed run may differ in
RESOLUTION_MODES = ("lo", "hi")        # the keys of BackboneSpec.res_modes (core/backbones/base.py)


@dataclass(frozen=True)
class DataSelection:
    """What a script reads: the dataset spec (with --frame-set applied), its root, and the split's name."""
    spec: DatasetSpec
    data_root: Path
    split_name: str


@dataclass(frozen=True)
class RowSelection:
    """The rows a script runs, in order, and how many qids of a --qids-file the split does not hold."""
    samples: List[Sample]
    qids_missing: int = 0


# ------------------------------------------------------------------ flags

def add_data_args(parser: Any, *, frame_set: bool = True) -> None:
    """Which benchmark split: --dataset --data-root --config --protocol --n-frames --split [--frame-set].
    `parser` is an ArgumentParser or one of its argument groups."""
    parser.add_argument("--dataset", default=DEFAULT_DATASET, choices=sorted(DATASETS))
    parser.add_argument("--data-root", type=Path, default=None, help="default: the dataset's data/ symlink")
    parser.add_argument("--config", default=None, help="MMReD config (seq_len_<N>); other datasets take --n-frames")
    parser.add_argument("--protocol", default=None, help="frame protocol for --n-frames (default: the dataset's first)")
    parser.add_argument("--n-frames", type=int, default=None, help="N; with --protocol it names the split")
    parser.add_argument("--split", default="test")
    if frame_set:
        parser.add_argument("--frame-set", default=None, help="video datasets: stored frames to read (native | 512)")


def add_model_args(parser: Any, *, resolution: bool = False) -> None:
    """Which backbone and how it sees a frame: --backbone --model --max-pixels [--res]. `resolution` adds --res
    for the scripts that pass it on to load_model (evaluate.py declares its own, next to --unit)."""
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE, choices=sorted(BACKBONES))
    parser.add_argument("--model", default=None, help="HF id / path overriding the backbone spec's model_id")
    parser.add_argument("--max-pixels", type=int, default=0, help="processor's pixel bound per frame (0 = its default)")
    if resolution:
        parser.add_argument("--res", choices=RESOLUTION_MODES, default=None,
                            help="the backbone's named resolution mode (replaces --max-pixels); InternVL: lo = one "
                                 "tile per frame, unset = the processor's dynamic tiling")


def add_output_args(parser: Any) -> None:
    """Where the run dir goes: --output (a new timestamped dir under it) or --resume (continue an existing one)."""
    parser.add_argument("--output", type=Path, default=None, help="a new run dir is created under this directory")
    parser.add_argument("--resume", type=Path, default=None,
                        help="an interrupted run's dir: its finished rows are kept, the rest are run (same flags)")


def add_row_args(parser: Any, *, limit: int, limit_help: str) -> None:
    """Which rows: --qtypes --limit --seed. The meaning of --limit is the script's (pass its default and help)."""
    parser.add_argument("--qtypes", nargs="+", default=None, help="default: all of the dataset's task types")
    parser.add_argument("--limit", type=int, default=limit, help=limit_help)
    parser.add_argument("--seed", type=int, default=0, help="seed of the class-interleaved row order")


# ------------------------------------------------------------------ resolve

def check_qtypes(spec: DatasetSpec, qtypes: Optional[Sequence[str]]) -> None:
    """Exit naming the task types the dataset does not have."""
    unknown = sorted(set(qtypes or ()) - set(spec.qtypes))
    if unknown:
        raise SystemExit(f"unknown qtypes for {spec.name}: {unknown}; known: {list(spec.qtypes)}")


def resolve_data(args: argparse.Namespace, *, unit: Optional[str] = None) -> DataSelection:
    """The data flags of add_data_args (+ --qtypes when the parser has it) as a DataSelection; `unit` is evaluate's
    --unit (the evidence-only regime). A flag combination the dataset cannot serve exits with its message."""
    spec = get_dataset(args.dataset)
    try:
        spec = spec.with_frame_set(getattr(args, "frame_set", None))
        split_name = spec.resolve_split(args.split, config=args.config, protocol=args.protocol,
                                        n_frames=args.n_frames, unit=unit)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    check_qtypes(spec, getattr(args, "qtypes", None))
    return DataSelection(spec=spec, data_root=args.data_root or Path(spec.default_root), split_name=split_name)


def resolve_backbone(args: argparse.Namespace) -> BackboneSpec:
    """--backbone as its spec, with --model replacing the HF id / path."""
    spec = get_backbone(args.backbone)
    if args.model:
        spec = replace(spec, model_id=str(args.model))
    return spec


# ------------------------------------------------------------------ rows

def read_qids(path: Path) -> List[str]:
    """One qid per line; blank lines and # comments are skipped."""
    if not path.is_file():
        raise SystemExit(f"--qids-file {path} does not exist")
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]


def rows_of_qtype(samples: Sequence[Sample], spec: DatasetSpec, qtype: str, seed: int, limit: int) -> List[Sample]:
    """The first `limit` rows of one task type in the class-interleaved order (the S1-S3 row budget)."""
    return stratified_order([s for s in samples if s.qtype == qtype], seed, key=spec.stratify_key)[:limit]


def rows_in_file_order(samples: Sequence[Sample], per_qtype: int) -> List[Sample]:
    """The first `per_qtype` rows of each task type in the file's order (the legacy eval_frozen semantics)."""
    taken: Dict[str, int] = {}
    kept = []
    for sample in samples:
        if taken.get(sample.qtype, 0) < per_qtype:
            kept.append(sample)
            taken[sample.qtype] = taken.get(sample.qtype, 0) + 1
    return kept


def rows_of_qids(samples: Sequence[Sample], qids_file: Path, split_name: str, strict: bool) -> RowSelection:
    """The rows a qids file names, in the file's order. A qid the split does not hold is an error when `strict`;
    otherwise it is skipped and counted (splits whose protocol cannot build every row)."""
    wanted = read_qids(qids_file)
    by_qid = {sample.qid: sample for sample in samples}
    missing = [qid for qid in wanted if qid not in by_qid]
    if missing and strict:
        raise SystemExit(f"{len(missing)} qids not in {split_name}: {missing[:5]}")
    if missing:
        print(f"[rows] {len(missing)} qids of {qids_file} are not in {split_name} (skipped)", flush=True)
    return RowSelection([by_qid[qid] for qid in wanted if qid in by_qid], qids_missing=len(missing))


def select_rows(samples: Sequence[Sample], data: DataSelection, *, qtypes: Optional[Sequence[str]], seed: int,
                qids_file: Optional[Path] = None, strict_qids: bool = True, limit: int = 0,
                limit_per_qtype: int = 0, per_qtype: int = 0) -> RowSelection:
    """One of four row budgets, the first that is set:
      qids_file        the named rows in the file's order
      limit_per_qtype  n rows per task type in the split file's order
      per_qtype        n rows per task type, each type in its own class-interleaved order
      (default)        the class-interleaved order over all rows, cut at `limit` when it is set."""
    spec = data.spec
    if qids_file is not None:
        return rows_of_qids(samples, qids_file, data.split_name, strict_qids)
    if limit_per_qtype:
        return RowSelection(rows_in_file_order(samples, limit_per_qtype))
    if per_qtype:
        kept: List[Sample] = []
        for qtype in (qtypes or spec.qtypes):
            kept += rows_of_qtype(samples, spec, qtype, seed, per_qtype)
        return RowSelection(kept)
    ordered = stratified_order(samples, seed, key=spec.stratify_key)
    return RowSelection(ordered[:limit] if limit else ordered)


def rows_per_stratum(rows: Sequence[Sample], spec: DatasetSpec, strata: Optional[Sequence[int]], limit: int,
                     skipped: Dict[str, int]) -> Iterator[Sample]:
    """The rows of ONE task type a probe measures, in the given order: `limit` rows, or with `strata` (--k-list)
    `limit` rows per listed stratum (spec.stratum: MMReD numeric gold, the needle count on video). A task type
    whose rows have no stratum takes `limit` rows whatever `strata` says. Rows that fail the dataset's integrity
    check or carry no evidence labels are left out and counted in `skipped` (gold_mismatch / no_evidence)."""
    stratified = bool(strata) and any(spec.stratum(sample) is not None for sample in rows)
    need = {stratum: limit for stratum in strata} if stratified else None
    n_done = 0
    for sample in rows:
        if need is None and n_done >= limit:
            break
        if need is not None and all(left <= 0 for left in need.values()):
            break
        if not spec.verify(sample):
            skipped["gold_mismatch"] += 1
            continue
        stratum = spec.stratum(sample)
        if need is not None and stratum is not None and need.get(stratum, 0) <= 0:
            continue
        if sample.evidence is None:
            skipped["no_evidence"] += 1
            continue
        yield sample
        if need is not None and stratum is not None:
            need[stratum] -= 1
        n_done += 1


# ------------------------------------------------------------------ model

def load_model(spec: BackboneSpec, *, max_pixels: int = 0, res: Optional[str] = None) -> ModelRuntime:
    """The frozen backbone with the processor's pixel bound, or the spec's named resolution mode `res`, applied.
    The loader is looked up on core.backbones.base at call time: tests/_golden.py swaps that one function for a
    tiny random model."""
    if res and max_pixels:
        raise SystemExit("give --res or --max-pixels, not both")
    runtime = bb.load_runtime(spec)
    bb.set_max_pixels(spec, runtime.processor, max_pixels)
    applied = bb.set_resolution(spec, runtime.processor, res)
    if applied:
        print(f"[model] resolution mode {res}: {applied}", flush=True)
    return runtime


# ------------------------------------------------------------------ run dir

def job_tag() -> str:
    """The SLURM job id, or "local" outside a job: the run-dir suffix of the capture and probe scripts."""
    return os.environ.get("SLURM_JOB_ID", "local")


def new_run_dir(output: Path, tag: str) -> Path:
    """Create and return <output>/<YYYYMMDD_HHMMSS>_<tag>."""
    run_dir = Path(output) / f"{time.strftime(RUN_STAMP_FORMAT)}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def git_state(repo: Path = REPO) -> Dict[str, Any]:
    """{"git_sha": the commit the code is at, "git_dirty": tracked files under core/ or experiments/ differ from
    it}; "unknown" / None when git cannot say (not a checkout, git missing, a hung NFS)."""
    def git(*command: str) -> "subprocess.CompletedProcess[str]":
        return subprocess.run(("git",) + command, cwd=repo, capture_output=True, text=True,
                              timeout=GIT_TIMEOUT_SECONDS)

    try:
        head = git("rev-parse", "HEAD")
        if head.returncode != 0:
            return {"git_sha": "unknown", "git_dirty": None}
        changed = git("diff", "--quiet", "HEAD", "--", *CODE_DIRS)
    except (OSError, subprocess.TimeoutExpired):
        return {"git_sha": "unknown", "git_dirty": None}
    return {"git_sha": head.stdout.strip(), "git_dirty": changed.returncode != 0}


def write_config(run_dir: Path, config: Mapping[str, Any]) -> None:
    """(Re)write <run_dir>/config.json with the git commit of the code added (git_sha, git_dirty); values json
    cannot encode (paths) are written as strings."""
    (run_dir / "config.json").write_text(json.dumps({**config, **git_state()}, indent=1, default=str))


def check_resume(run_dir: Path, config: Mapping[str, Any]) -> None:
    """Exit unless `run_dir` is a run of these flags: every key of `config` (what this invocation would write) must
    equal the stored config.json, except the keys a resumed run legitimately changes (RESUME_FREE_KEYS)."""
    stored_path = run_dir / "config.json"
    if not stored_path.is_file():
        raise SystemExit(f"--resume {run_dir}: no config.json there (not a run dir of this script)")
    stored = json.loads(stored_path.read_text())
    now = json.loads(json.dumps(config, default=str))
    differing = [f"{key}: stored {stored.get(key)!r}, now {value!r}" for key, value in now.items()
                 if key not in RESUME_FREE_KEYS and stored.get(key) != value]
    if differing:
        raise SystemExit(f"--resume {run_dir}: the flags differ from the run's config.json:\n  "
                         + "\n  ".join(differing))


def open_run_dir(args: argparse.Namespace, tag: str, config: Mapping[str, Any]) -> Path:
    """The run dir of this invocation: a new <output>/<stamp>_<tag> with its config.json written, or --resume's dir
    after check_resume (its config.json is left as the first invocation wrote it)."""
    if (args.output is None) == (args.resume is None):
        raise SystemExit("give --output (a new run) or --resume RUN_DIR (continue one), not both")
    if args.resume is None:
        run_dir = new_run_dir(args.output, tag)
        write_config(run_dir, config)
        return run_dir
    if not args.resume.is_dir():
        raise SystemExit(f"--resume {args.resume}: no such directory")
    check_resume(args.resume, config)
    return args.resume


class RowWriter:
    """A csv written one row at a time (append, flush, fsync): a walltime kill loses at most the row in flight.

        writer = RowWriter(run_dir / "eval.csv", resume=args.resume is not None)
        if sample.qid in writer.done_qids: ...          # resume: the row is on disk, as strings, in writer.rows
        writer.write(record)                            # the first row's keys are the header
        writer.close()

    resume=True re-opens a file an interrupted run left (a torn last line is cut off) and appends to it; the first
    new row must have the header's columns. resume=False refuses a file that already exists. `empty_header` is the
    header a run with no rows leaves (the file is never left empty)."""

    def __init__(self, path: Path, resume: bool = False, empty_header: Sequence[str] = ("qid",)) -> None:
        self.path = Path(path)
        self.rows: List[Dict[str, str]] = []
        self._columns: Optional[List[str]] = None
        self._empty_header = list(empty_header)
        if resume:
            self._load()
        elif self.path.exists():
            raise SystemExit(f"{self.path} exists; continue that run with --resume {self.path.parent}")
        self._handle: TextIO = open(self.path, "a", newline="")
        self._writer: Optional[csv.DictWriter] = None

    def _load(self) -> None:
        """Read what the interrupted run wrote, after cutting a last line that has no line end (a torn write)."""
        if not self.path.exists():
            return
        content = self.path.read_bytes()
        complete = content[:content.rfind(b"\n") + 1]
        if len(complete) != len(content):
            os.truncate(self.path, len(complete))
        with open(self.path, newline="") as handle:
            reader = csv.DictReader(handle)
            self.rows = list(reader)
            self._columns = list(reader.fieldnames) if reader.fieldnames else None

    @property
    def done_qids(self) -> Set[str]:
        """The qids of the rows the file held when it was re-opened."""
        return {row["qid"] for row in self.rows}

    def _durable(self) -> None:
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def _start(self, columns: List[str]) -> None:
        """Bind the csv writer to `columns`: write them as the header of a new file, or check them against the
        header of a resumed one."""
        if self._columns is None:
            self._columns = columns
            self._writer = csv.DictWriter(self._handle, fieldnames=columns)
            self._writer.writeheader()
            return
        if columns != self._columns:
            raise SystemExit(f"{self.path}: its columns {self._columns} are not this run's {columns}; "
                             "resume with the flags of the interrupted run")
        self._writer = csv.DictWriter(self._handle, fieldnames=columns)

    def write(self, record: Mapping[str, Any]) -> None:
        if self._writer is None:
            self._start(list(record.keys()))
        self._writer.writerow(record)
        self._durable()

    def close(self) -> None:
        if self._columns is None:                        # no row at all: leave the header of an empty run
            self._start(self._empty_header)
            self._durable()
        self._handle.close()
