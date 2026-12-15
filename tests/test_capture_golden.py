#!/usr/bin/env python3
"""Characterisation test of experiments/gate_capture.py: its main() is run end to end on CPU and config.json,
meta.json, rows.csv and the arrays of capture.npz (as a digest: dtype, shape, sha256 per array) are compared with
tests/golden/capture/<scenario>/ (tests/_golden.py says how the runs are made small and repeatable).

Scenarios: the four capture arms on the dense path (plain, qfirst, fenced_qlast, fenced_qfirst), fenced_qfirst on
the batched path (--fast), on MMReD fixture rows and on the synthetic VNBench-shaped tree (planted N = 8).

Run: python tests/test_capture_golden.py        (GOLDEN_UPDATE=1 rewrites the goldens)
"""
from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

_REPO = Path(__file__).resolve().parents[1]
for _path in (str(_REPO), str(_REPO / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import _golden  # noqa: E402
from experiments import gate_capture  # noqa: E402

RUN_FILES = ("config.json", "meta.json", "capture.npz", "rows.csv")
MMRED_ROWS = ("--config", "seq_len_8")
PLANTED_ROWS = ("--protocol", "planted", "--n-frames", "8")


@dataclass(frozen=True)
class Scenario:
    """One gate_capture.py command line. --hs-layers is always given: the backbone's default probe layers (12, 20,
    24) do not exist in the tiny model's 3."""
    name: str
    dataset: str
    rows: Tuple[str, ...]
    flags: Tuple[str, ...]


SCENARIOS: Tuple[Scenario, ...] = (
    Scenario("mmred_fenced_qfirst_dense", "mmred", MMRED_ROWS,
             ("--arm", "fenced_qfirst", "--limit", "2", "--hs-layers", "1", "2", "3")),
    Scenario("mmred_fenced_qfirst_fast", "mmred", MMRED_ROWS,
             ("--arm", "fenced_qfirst", "--fast", "--limit", "2", "--hs-layers", "1", "2", "3")),
    Scenario("mmred_fenced_qlast_dense", "mmred", MMRED_ROWS,
             ("--arm", "fenced_qlast", "--limit", "1", "--hs-layers", "2", "3")),
    Scenario("mmred_plain_dense", "mmred", MMRED_ROWS,
             ("--arm", "plain", "--limit", "1", "--qtypes", "first_app", "steps_in_room", "--hs-layers", "2")),
    Scenario("video_fenced_qfirst_fast", "vnbench", PLANTED_ROWS,
             ("--arm", "fenced_qfirst", "--fast", "--hs-layers", "2")),
    Scenario("video_qfirst_dense", "vnbench", PLANTED_ROWS,
             ("--arm", "qfirst", "--frame-set", "native", "--max-pixels", "12544", "--limit", "1", "--hs-layers", "2")),
)


def command(scenario: Scenario, tmp_root: Path) -> List[str]:
    return ["--dataset", scenario.dataset, "--data-root", str(tmp_root / scenario.dataset), *scenario.rows,
            *scenario.flags, "--output", str(tmp_root / "out" / scenario.name)]


def test_capture_scenarios() -> None:
    model = _golden.tiny_model()
    if model is None:
        return
    failures: List[str] = []
    with tempfile.TemporaryDirectory() as tmp, _golden.tiny_backbone(model):
        tmp_root = Path(tmp)
        _golden.write_mmred_root(tmp_root / "mmred")
        _golden.write_video_root(tmp_root / "vnbench")
        for scenario in SCENARIOS:
            _golden.run_script(gate_capture.main, command(scenario, tmp_root))
            run_dir = _golden.only_run_dir(tmp_root / "out" / scenario.name)
            try:
                _golden.check_golden("capture", scenario.name, _golden.run_files(run_dir, RUN_FILES, tmp_root))
            except AssertionError as exc:
                failures.append(str(exc))
                print(f"  [golden MISMATCH] capture/{scenario.name}")
    assert not failures, f"{len(failures)} of {len(SCENARIOS)} scenarios differ:\n\n" + "\n\n".join(failures)


if __name__ == "__main__":
    test_capture_scenarios()
    print("ALL OK")
