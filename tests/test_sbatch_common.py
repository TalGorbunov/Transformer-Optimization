"""CPU tests for sbatch/lib/common.sh: the shell rules that repeat a rule of core/ stay equal to it.
Run: python tests/test_sbatch_common.py

  dataset_root   == DatasetSpec.default_root for every registered dataset (core/data)
  stage_video    stages the two directories core.data.videoqa.frame_dirs names for the frame set, and reads the
                 source root when a tarball is missing or STAGE=0
  run_logged     DRY_RUN=1 prints the command and creates nothing
"""
from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Dict, Optional

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.data import DATASETS
from core.data.videoqa import frame_dirs

COMMON = _REPO / "sbatch" / "lib" / "common.sh"
JOB_KNOBS = ("DRY_RUN", "STAGE", "TMPDIR", "SLURM_JOB_ID", "DATA_SRC")   # what a surrounding job may have exported


def run_shell(body: str, knobs: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess:
    """`body` in a bash that has sourced common.sh (which cds to the repo root), with only the given knobs set."""
    env = {key: value for key, value in os.environ.items() if key not in JOB_KNOBS}
    env["REPO_ROOT"] = str(_REPO)
    env.update(knobs or {})
    return subprocess.run(["bash", "-c", f'source "{COMMON}"\n{body}'], env=env, capture_output=True, text=True)


def staged_root(source: Path, arguments: str, knobs: Dict[str, str]) -> str:
    """The DATA_ROOT that `stage_video <source> <arguments>` exports."""
    result = run_shell(f'stage_video "{source}" {arguments}\necho "RESULT $DATA_ROOT"', knobs)
    assert result.returncode == 0, (result.stdout, result.stderr)
    return result.stdout.strip().split("\n")[-1].removeprefix("RESULT ")


def make_video_root(root: Path, frame_set: str) -> None:
    """A toy dataset root: json/rows.json and the two tarballs of one frame set, one frame each."""
    (root / "json").mkdir(parents=True)
    (root / "json" / "rows.json").write_text("[]")
    for folder in frame_dirs(frame_set):
        (root / folder / "q0").mkdir(parents=True)
        (root / folder / "q0" / "frame_0000.jpg").write_bytes(b"jpg")
        with tarfile.open(root / f"{folder}.tar", "w") as archive:
            archive.add(root / folder, arcname=folder)


def test_dataset_root_matches_the_specs() -> None:
    for name, spec in DATASETS.items():
        result = run_shell(f"dataset_root {name}")
        assert result.returncode == 0, (name, result.stderr)
        assert result.stdout.strip() == spec.default_root, (name, result.stdout, spec.default_root)


def test_dataset_root_refuses_an_unknown_name() -> None:
    result = run_shell("dataset_root no_such_dataset")
    assert result.returncode == 2 and result.stdout == "" and "no_such_dataset" in result.stderr


def test_stage_video_stages_the_frame_set_the_job_reads() -> None:
    for frame_set in ("native", "512"):
        with tempfile.TemporaryDirectory() as work:
            source, node = Path(work) / "toyset", Path(work) / "node"
            make_video_root(source, frame_set)
            node.mkdir()
            assert staged_root(source, frame_set, {"TMPDIR": str(node), "STAGE": "1"}) == str(node / "toyset")
            for folder in frame_dirs(frame_set):
                assert (node / "toyset" / folder / "q0" / "frame_0000.jpg").is_file(), (frame_set, folder)
            assert (node / "toyset" / "json" / "rows.json").is_file()


def test_stage_video_defaults_to_the_native_set() -> None:
    with tempfile.TemporaryDirectory() as work:
        source, node = Path(work) / "toyset", Path(work) / "node"
        make_video_root(source, "native")
        node.mkdir()
        assert staged_root(source, "", {"TMPDIR": str(node), "STAGE": "1"}) == str(node / "toyset")
        assert (node / "toyset" / frame_dirs("native")[0]).is_dir()


def test_stage_video_reads_the_source_when_it_cannot_stage() -> None:
    with tempfile.TemporaryDirectory() as work:
        source, node = Path(work) / "toyset", Path(work) / "node"
        make_video_root(source, "native")
        node.mkdir()
        # the root holds no pool.tar: the "512" set was never stored
        assert staged_root(source, "512", {"TMPDIR": str(node), "STAGE": "1"}) == str(source)
        assert staged_root(source, "native", {"TMPDIR": str(node), "STAGE": "0"}) == str(source)
        assert not (node / "toyset" / frame_dirs("native")[0]).exists()
        assert staged_root(source, "native", {"STAGE": "1"}) == str(source)       # no TMPDIR: not on a node


def test_dry_run_prints_the_command_and_creates_nothing() -> None:
    with tempfile.TemporaryDirectory() as work:
        output = Path(work) / "run"
        dry = run_shell(f'run_logged "{output}" touch "{output}/made"', {"DRY_RUN": "1"})
        assert "[run_logged] cmd: touch" in dry.stdout and "[DRY_RUN] not executing" in dry.stdout
        assert not output.exists()
        real = run_shell(f'run_logged "{output}" touch "{output}/made"')
        assert real.returncode == 0, real.stderr
        assert (output / "made").is_file() and (output / "runner-local.log").is_file()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("ALL OK")
