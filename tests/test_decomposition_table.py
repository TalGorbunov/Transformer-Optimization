"""CPU tests for experiments/tables/decomposition_table.py on synthetic run dirs: a reading's accuracy and interval
are core.metrics.bootstrap_ci's over its rows; a paired difference is taken on the qids both readings have, is
exactly 0 with a zero-width interval for identical readings, and excludes 0 for a consistent gap; replicates of a
reading enter as their per-row mean and show their min-max; a cells line must name exactly one finished run.

Run: python tests/test_decomposition_table.py
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from core.metrics import bootstrap_ci  # noqa: E402
from experiments.tables import decomposition_table as table  # noqa: E402

N_ROWS = 200


def write_run(root: Path, name: str, correct: Dict[str, int], finished: bool = True) -> Path:
    """<root>/<name>/20260101_000000_x/ with an eval.csv of the given qid -> correct (two qtypes by qid parity)."""
    run = root / name / "20260101_000000_x"
    run.mkdir(parents=True)
    lines = ["qid,qtype,correct"] + [f"{qid},{'even' if int(qid[1:]) % 2 == 0 else 'odd'},{flag}"
                                     for qid, flag in correct.items()]
    (run / "eval.csv").write_text("\n".join(lines) + "\n")
    if finished:
        (run / "report.txt").write_text("done\n")
    return run


def flags(rate_pattern: Sequence[int]) -> Dict[str, int]:
    return {f"q{index}": rate_pattern[index % len(rate_pattern)] for index in range(N_ROWS)}


def run_main(argv: List[str]) -> str:
    saved = list(sys.argv)
    sys.argv = ["decomposition_table.py", *argv]
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            assert table.main() == 0
    finally:
        sys.argv[:] = saved
    return out.getvalue()


def exit_message(call, *args) -> str:
    try:
        call(*args)
    except SystemExit as exc:
        return str(exc)
    raise AssertionError("expected SystemExit")


def test_paired_difference() -> None:
    a, b = flags([1, 1, 1, 0]), flags([1, 0, 1, 0])               # 0.75 vs 0.50; a >= b on every row
    a_rows, b_rows = {q: float(v) for q, v in a.items()}, {q: float(v) for q, v in b.items()}
    mean, low, high, rows = table.paired_difference(a_rows, b_rows)
    assert rows == N_ROWS and abs(mean - 0.25) < 1e-12 and 0 < low < 0.25 < high < 0.5
    same = table.paired_difference(a_rows, a_rows)
    assert same == (0.0, 0.0, 0.0, N_ROWS), "identical readings: no difference, zero-width interval"
    fewer = {q: v for q, v in b_rows.items() if int(q[1:]) < 50}
    assert table.paired_difference(a_rows, fewer)[3] == 50, "only the shared qids are paired"
    assert table.paired_difference(a_rows, {})[3] == 0
    unpaired_low, unpaired_high = bootstrap_ci([a_rows[q] - b_rows[q] for q in a_rows], n_boot=10000)
    assert abs(low - unpaired_low) < 1e-12 and abs(high - unpaired_high) < 1e-12, "same resampling rule as core.metrics"


def test_cells_and_table() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        plain, oracle = flags([1, 0, 1, 0]), flags([1, 1, 1, 0])
        gated = [flags([1, 1, 1, 0]), flags([1, 0, 1, 1]), flags([1, 1, 0, 0])]
        run_p = write_run(root, "P", plain)
        write_run(root, "O", oracle)
        for seed, replicate in enumerate(gated):
            write_run(root, f"G_seed{seed}", replicate)
        cells_file = root / "cells.tsv"
        cells_file.write_text("cell\treading\trun\n# a comment\n"
                              f"demo\tP\t{run_p}\n"                         # a run dir
                              f"demo\tO\t{root / 'O'}\n"                    # an output root with one finished run
                              + "".join(f"demo\tG\t{root}/G_seed{seed}/*\n" for seed in range(3)))   # patterns
        cells = table.read_cells(cells_file)
        assert list(cells) == ["demo"] and list(cells["demo"]) == ["P", "O", "G"]
        reading_g = cells["demo"]["G"]
        assert len(reading_g.runs) == 3 and reading_g.replicate_accuracies == [0.75, 0.75, 0.5]
        per_row = reading_g.per_row
        assert abs(per_row["q0"] - 1.0) < 1e-12 and abs(per_row["q1"] - 2 / 3) < 1e-12 and len(per_row) == N_ROWS
        text = run_main(["--cells", str(cells_file), "--differences", "G-P", "O-P", "G-O", "X-P", "--by-qtype",
                         "--out", str(root / "TABLE.md")])
        assert (root / "TABLE.md").read_text() == text.split("wrote")[0]
        low, high = bootstrap_ci([float(plain[qid]) for qid in sorted(plain)])       # rows in sorted-qid order
        assert f"| P | {N_ROWS} | 0.500 | [{low:.3f}, {high:.3f}] |  |" in text
        assert "| G | 200 | 0.667 |" in text and "0.667 (0.500-0.750; 3 replicates) |" in text
        assert "| O - P | 200 | +0.250 |" in text and text.count("| yes |") >= 1
        assert "| G - O |" in text and "X - P" not in text, "a difference with a missing reading is left out"
        assert "| even | 1.00 (100) | 1.00 (100) |" in text and "| odd | 0.00 (100) | 0.50 (100) |" in text
        assert f"`{run_p}`" in text, "every number names its run dir"

        write_run(root, "unfinished", plain, finished=False)
        assert "expected one finished run" in exit_message(table.finished_run, str(root / "unfinished"))
        (root / "O" / "20260102_000000_y").mkdir()
        ((root / "O" / "20260102_000000_y") / "report.txt").write_text("done\n")
        assert "expected one finished run" in exit_message(table.finished_run, str(root / "O"))
        bad = root / "bad.tsv"
        bad.write_text("cell,reading,run\n")
        assert "tab-separated header" in exit_message(table.read_cells, bad)
        assert "A-B pairs" in exit_message(run_main, ["--cells", str(cells_file), "--differences", "G"])


def test_replicates_use_shared_rows() -> None:
    reading = table.Reading("G", [Path("a"), Path("b")], [{"q0": 1.0, "q1": 0.0}, {"q1": 1.0, "q2": 1.0}],
                            {"q0": "t", "q1": "t", "q2": "t"})
    assert reading.per_row == {"q1": 0.5} and reading.replicate_accuracies == [0.5, 1.0]
    assert np.isclose(table.paired_difference(reading.per_row, {"q1": 0.0})[0], 0.5)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("ALL OK")
