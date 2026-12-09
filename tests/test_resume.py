#!/usr/bin/env python3
"""Kill-and-resume tests (restructure step R8): a run of experiments/evaluate.py or experiments/gate_capture.py that
dies mid-loop and is continued with --resume leaves the files of a run that was never interrupted.

How a kill is simulated: the script's per-row function (evaluate.run_row / gate_capture.capture_row) raises
KeyboardInterrupt on its (k+1)-th call. By then the first k rows are on disk (RowWriter: append, flush, fsync).
Each case then checks what the dead run left, damages its tail the way a kill inside a write would (half a csv
line; a row's states without its line), resumes with the same flags, and compares with an uninterrupted run:

  evaluate      eval.csv, summary.csv, report.txt byte for byte; config.json equal apart from the output path
  gate_capture  rows.csv byte for byte, capture.npz array for array (digest), meta.json by value

Also: --resume with a different flag, on a finished run, or together with --output exits with a message.
The model is the tiny random Qwen2.5-VL of the golden tests (tests/_golden.py). Run: python tests/test_resume.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

_REPO = Path(__file__).resolve().parents[1]
for _path in (str(_REPO), str(_REPO / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import _golden  # noqa: E402
import test_evaluate_golden as eval_golden  # noqa: E402
from experiments import evaluate, gate_capture  # noqa: E402

MMRED_ROWS = eval_golden.MMRED_ROWS
PLANTED_ROWS = eval_golden.PLANTED_ROWS
TWO_PASS = eval_golden.TWO_PASS
MAX_NEW = ("--max-new-tokens", eval_golden.MAX_NEW_TOKENS)
EVAL_FILES = ("eval.csv", "summary.csv", "report.txt")
TORN_CSV_LINE = b"0009999,steps_in_room,8,int"          # a line cut before its end: no line terminator

# (name, dataset, row flags, flags under test, rows finished before the kill)
EVAL_CASES: Tuple[Tuple[str, str, Tuple[str, ...], Tuple[str, ...], int], ...] = (
    ("gated_dense", "mmred", MMRED_ROWS, ("--arm", "gated", "--limit", "7"), 3),
    ("twopass_gate", "mmred", MMRED_ROWS, TWO_PASS + ("--gate-npz", "{gate}", "--limit", "6"), 2),
    ("video_merged_letters", "vnbench", PLANTED_ROWS, TWO_PASS + ("--merge-kept-runs", "--readout", "letters"), 4),
    ("plain_killed_at_once", "mmred", MMRED_ROWS, ("--arm", "plain", "--limit", "3"), 0),
)
CAPTURE_CASES: Tuple[Tuple[str, str, Tuple[str, ...], Tuple[str, ...], int], ...] = (
    ("fenced_fast", "mmred", MMRED_ROWS,
     ("--arm", "fenced_qfirst", "--fast", "--limit", "2", "--hs-layers", "2", "3"), 5),
    ("plain_dense", "mmred", MMRED_ROWS,
     ("--arm", "plain", "--limit", "1", "--qtypes", "first_app", "steps_in_room", "who_spend", "--hs-layers", "2"), 1),
    ("video_fast", "vnbench", PLANTED_ROWS, ("--arm", "fenced_qfirst", "--fast", "--hs-layers", "2"), 2),
)


def dies_after(function: Callable[..., Any], rows: int) -> Callable[..., Any]:
    """`function`, except that the call after its `rows`-th successful return raises KeyboardInterrupt (the kill);
    a call that raises (a skipped row) is not counted."""
    returned = [0]

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if returned[0] >= rows:
            raise KeyboardInterrupt("simulated walltime kill")
        result = function(*args, **kwargs)
        returned[0] += 1
        return result

    return wrapped


def run_killed(module: Any, row_function: str, argv: Sequence[str], rows: int) -> None:
    """Run module.main() on `argv` with its per-row function dying after `rows` rows."""
    original = getattr(module, row_function)
    setattr(module, row_function, dies_after(original, rows))
    try:
        _golden.run_script(module.main, argv)
    except KeyboardInterrupt:
        return
    finally:
        setattr(module, row_function, original)
    raise AssertionError(f"{module.__name__} finished although {row_function} was to die after {rows} rows")


def exit_message(main: Callable[[], int], argv: Sequence[str]) -> str:
    try:
        _golden.run_script(main, argv)
    except SystemExit as exc:
        return str(exc)
    raise AssertionError(f"{list(argv)} must exit")


def base_command(dataset: str, rows: Sequence[str], flags: Sequence[str], tmp_root: Path) -> List[str]:
    gate = str(tmp_root / f"gate_{dataset}.npz")
    return ["--dataset", dataset, "--data-root", str(tmp_root / dataset), *rows,
            *[flag.replace("{gate}", gate) for flag in flags]]


def config_without_output(run_dir: Path) -> Any:
    config = json.loads((run_dir / "config.json").read_text())
    config.pop("output")
    return config


def check_evaluate_case(name: str, dataset: str, rows: Tuple[str, ...], flags: Tuple[str, ...], n_before: int,
                        tmp_root: Path) -> None:
    command = base_command(dataset, rows, flags, tmp_root) + list(MAX_NEW)
    whole_out, killed_out = tmp_root / "whole" / name, tmp_root / "killed" / name
    _golden.run_script(evaluate.main, command + ["--output", str(whole_out)])
    whole = _golden.only_run_dir(whole_out)
    run_killed(evaluate, "run_row", command + ["--output", str(killed_out)], n_before)
    killed = _golden.only_run_dir(killed_out)
    lines = (killed / "eval.csv").read_bytes().splitlines(keepends=True)
    assert len(lines) == (n_before + 1 if n_before else 0), f"{name}: the dead run left {len(lines)} csv lines"
    assert (whole / "eval.csv").read_bytes().startswith(b"".join(lines)), f"{name}: not a prefix of the whole run"
    assert not (killed / "report.txt").exists() and not (killed / "summary.csv").exists()
    with open(killed / "eval.csv", "ab") as handle:
        handle.write(TORN_CSV_LINE)
    different = [flag if flag != "--limit" else "--per-qtype" for flag in command]
    if different != command:
        message = exit_message(evaluate.main, different + ["--resume", str(killed)])
        assert "flags differ" in message and "limit" in message, message
    assert "not both" in exit_message(evaluate.main, command + ["--resume", str(killed), "--output", str(killed_out)])
    assert "not both" in exit_message(evaluate.main, command)
    _golden.run_script(evaluate.main, command + ["--resume", str(killed)])
    assert _golden.only_run_dir(killed_out) == killed, "a resumed run makes no new run dir"
    for file_name in EVAL_FILES:
        assert (killed / file_name).read_bytes() == (whole / file_name).read_bytes(), f"{name}: {file_name} differs"
    assert config_without_output(killed) == config_without_output(whole), f"{name}: config.json differs"
    assert "is complete" in exit_message(evaluate.main, command + ["--resume", str(killed)])
    print(f"  evaluate/{name}: killed after {n_before} rows, resumed == uninterrupted "
          f"({len((whole / 'eval.csv').read_bytes().splitlines()) - 1} rows)")


def check_capture_case(name: str, dataset: str, rows: Tuple[str, ...], flags: Tuple[str, ...], n_before: int,
                       tmp_root: Path) -> None:
    command = base_command(dataset, rows, flags, tmp_root)
    whole_out, killed_out = tmp_root / "whole_capture" / name, tmp_root / "killed_capture" / name
    _golden.run_script(gate_capture.main, command + ["--output", str(whole_out)])
    whole = _golden.only_run_dir(whole_out)
    run_killed(gate_capture, "capture_row", command + ["--output", str(killed_out)], n_before)
    killed = _golden.only_run_dir(killed_out)
    lines = (killed / gate_capture.ROWS_FILE).read_bytes().splitlines(keepends=True)
    assert len(lines) == n_before + 1, f"{name}: the dead run left {len(lines)} lines in rows.csv"
    assert (whole / gate_capture.ROWS_FILE).read_bytes().startswith(b"".join(lines))
    states = killed / gate_capture.STATES_FILE
    assert states.stat().st_size > 0 and not (killed / "capture.npz").exists() and not (whole / states.name).exists()
    with open(states, "ab") as handle:                   # a row's states whose rows.csv line was never written
        handle.write(b"\x00" * 1234)
    _golden.run_script(gate_capture.main, command + ["--resume", str(killed)])
    assert (killed / gate_capture.ROWS_FILE).read_bytes() == (whole / gate_capture.ROWS_FILE).read_bytes(), name
    assert _golden.npz_digest(killed / "capture.npz") == _golden.npz_digest(whole / "capture.npz"), name
    assert json.loads((killed / "meta.json").read_text()) == json.loads((whole / "meta.json").read_text()), name
    assert not states.exists(), "the states file is removed once capture.npz is written"
    assert "is complete" in exit_message(gate_capture.main, command + ["--resume", str(killed)])
    print(f"  gate_capture/{name}: killed after {n_before} rows, resumed == uninterrupted")


def run_cases(only: Optional[str] = None) -> None:
    model = _golden.tiny_model()
    if model is None:
        return
    with tempfile.TemporaryDirectory() as tmp, _golden.tiny_backbone(model):
        tmp_root = Path(tmp)
        _golden.write_mmred_root(tmp_root / "mmred")
        _golden.write_video_root(tmp_root / "vnbench")
        if only != "capture":
            eval_golden.write_gate(tmp_root / "gate_mmred.npz", "mmred", MMRED_ROWS, tmp_root)
            for case in EVAL_CASES:
                check_evaluate_case(*case, tmp_root)
        if only != "evaluate":
            for case in CAPTURE_CASES:
                check_capture_case(*case, tmp_root)


def test_evaluate_resume() -> None:
    run_cases("evaluate")


def test_gate_capture_resume() -> None:
    run_cases("capture")


if __name__ == "__main__":
    test_evaluate_resume()
    test_gate_capture_resume()
    print("ALL OK")
