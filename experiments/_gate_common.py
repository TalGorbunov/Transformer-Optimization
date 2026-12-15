"""What the gate scripts share about a gate_capture.py run: finding it and reading it row by row.

  single_run_dir   a run dir given directly, or the one finished run under an output root
  load_capture     capture.npz as a Capture (per-frame arrays + the slot states), frames grouped into rows
  read_groups      the group names of a --train-groups-file (gate_fit.py --save-gate, gate_folds.py)

Used by experiments/gate_folds.py and experiments/select_frames.py; pinned by tests/test_select_frames.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Set

import numpy as np

CAPTURE_FILE = "capture.npz"


@dataclass(frozen=True)
class CaptureRow:
    """One captured sample: its frames are capture rows first .. first + n_frames - 1, in frame order."""
    qid: str
    group: str
    first: int
    n_frames: int


@dataclass(frozen=True)
class Capture:
    """A gate_capture.py run. `states` is [frames, layers, hidden] float16; `layers` are legacy layer numbers
    (decoder module + 1), one per position of the layer axis; `is_evidence` is per frame."""
    run_dir: Path
    states: np.ndarray
    layers: List[int]
    is_evidence: np.ndarray
    rows: List[CaptureRow]


def single_run_dir(path: Path, marker: str) -> Path:
    """`path` when it holds `marker`; otherwise the one directory under it that does. Exits naming what it found
    when there is none or more than one (an output root with a rerun: name the run dir)."""
    path = Path(path)
    if (path / marker).is_file():
        return path
    if not path.is_dir():
        raise SystemExit(f"{path}: no such directory")
    finished = sorted(child for child in path.iterdir() if (child / marker).is_file())
    if len(finished) != 1:
        raise SystemExit(f"{path}: expected one run dir with {marker}, found {[child.name for child in finished]}")
    return finished[0]


def rows_of_frames(qids: np.ndarray, groups: np.ndarray, frames: np.ndarray, path: Path) -> List[CaptureRow]:
    """The capture's samples from its per-frame arrays: a sample is a run of one qid whose frame indices count up
    from 0 (gate_capture.py writes them so)."""
    rows: List[CaptureRow] = []
    starts = [index for index in range(len(qids)) if index == 0 or qids[index] != qids[index - 1]]
    for first, end in zip(starts, starts[1:] + [len(qids)]):
        if frames[first:end].tolist() != list(range(end - first)):
            raise SystemExit(f"{path}: the frames of {qids[first]} are not 0..{end - first - 1} in order")
        rows.append(CaptureRow(qid=str(qids[first]), group=str(groups[first]), first=first, n_frames=end - first))
    if len({row.qid for row in rows}) != len(rows):
        raise SystemExit(f"{path}: a qid appears in two separate runs of frames")
    return rows


def load_capture(path: Path) -> Capture:
    """The capture of the run dir at `path` (or of the one finished run under it)."""
    run_dir = single_run_dir(path, CAPTURE_FILE)
    arrays = np.load(run_dir / CAPTURE_FILE, allow_pickle=False)
    missing = [name for name in ("X", "qid", "group", "frame", "is_evid", "layers") if name not in arrays.files]
    if missing:
        raise SystemExit(f"{run_dir / CAPTURE_FILE}: no arrays {missing} (a capture from before the group seam?)")
    rows = rows_of_frames(arrays["qid"], arrays["group"], arrays["frame"], run_dir / CAPTURE_FILE)
    return Capture(run_dir=run_dir, states=arrays["X"], layers=[int(layer) for layer in arrays["layers"]],
                   is_evidence=arrays["is_evid"].astype(bool), rows=rows)


def read_groups(path: Path) -> Set[str]:
    """The group names of a train-groups file: one per line, # comments and blank lines skipped."""
    if not path.is_file():
        raise SystemExit(f"no groups file {path}")
    lines = (line.strip() for line in path.read_text().splitlines())
    return {line for line in lines if line and not line.startswith("#")}
