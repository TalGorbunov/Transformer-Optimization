#!/usr/bin/env python3
"""Characterisation test of experiments/evaluate.py: its main() is run end to end on CPU for every reading the
script offers, and config.json, eval.csv, summary.csv and report.txt of each run dir are compared byte for byte with
tests/golden/evaluate/<scenario>/ (tests/_golden.py says how the runs are made small and repeatable).

Scenarios (MMReD fixture rows / the synthetic VNBench-shaped tree):
  one-pass   plain, question-first, dense fenced (--arm and the --layout/--fence flags), dense oracle gate,
             batched fenced and gated (--fast), a fitted gate on the batched path, text-only (--no-frames),
             evidence-only (--unit), the letter readout on the dense plain / dense fenced paths, the constrained
             readout (plain, and the scan-free two-pass read);
  two-pass   oracle, a fitted gate (--gate-npz), --kept-from, --merge-kept-runs, every --two-pass-positions mode,
             --two-pass-mask fenced, --two-pass-captions timestamps, each under generation or the letter readout;
  rows       --limit, --per-qtype, --limit-per-qtype, --qtypes, --qids-file (strict and with a missing qid),
             --protocol planted / uniform, --frame-set, --max-pixels, --res.

Run: python tests/test_evaluate_golden.py        (GOLDEN_UPDATE=1 rewrites the goldens)
"""
from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
for _path in (str(_REPO), str(_REPO / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import _golden  # noqa: E402
from experiments import evaluate, gate_capture  # noqa: E402

RUN_FILES = ("config.json", "eval.csv", "summary.csv", "report.txt")
TINY_HIDDEN = 64                 # hidden size of the tiny model: the fitted gate's width
GATE_LEGACY_LAYER = 2            # legacy numbering: the gate reads decoder module 1 of the tiny model's 3
GATE_SD_FLOOR = 1e-3             # a coordinate that is constant over the captured slots must not divide by zero
MAX_NEW_TOKENS = "4"             # a random model never stops by itself; four tokens bound the cache-free decodes
CONSTRAINED = ("--readout", "constrained", "--max-new-tokens", "16")    # room for an answer spelled letter by letter
MMRED_ROWS = ("--config", "seq_len_8")
PLANTED_ROWS = ("--protocol", "planted", "--n-frames", "8")
TWO_PASS = ("--arm", "gated", "--fast", "--two-pass")
MMRED_QIDS = ("0003633", "0003834", "0004273", "0004694", "0004523")     # one row of five qtypes
VIDEO_QIDS = ("hay01_ret_edit1", "hay02_cnt_edit1", "hay03_missing")      # the last is not in the tree


@dataclass(frozen=True)
class Scenario:
    """One evaluate.py command line: the dataset, its row-naming flags, and the flags under test. `{gate}`,
    `{qids}` and `{kept:<scenario>}` in the flags are replaced by the temp files / an earlier scenario's eval.csv."""
    name: str
    dataset: str
    rows: Tuple[str, ...]
    flags: Tuple[str, ...]


SCENARIOS: Tuple[Scenario, ...] = (
    Scenario("mmred_plain", "mmred", MMRED_ROWS, ("--arm", "plain", "--limit", "6")),
    Scenario("mmred_qfirst_per_qtype", "mmred", MMRED_ROWS,
             ("--arm", "qfirst", "--per-qtype", "1", "--qtypes", "first_app", "steps_in_room", "who_spend")),
    Scenario("mmred_fenced_dense", "mmred", MMRED_ROWS, ("--arm", "fenced_qfirst", "--limit", "4")),
    Scenario("mmred_gated_dense", "mmred", MMRED_ROWS, ("--arm", "gated", "--limit", "5")),
    Scenario("mmred_fence_flags", "mmred", MMRED_ROWS, ("--layout", "paper", "--fence", "--limit-per-qtype", "1")),
    Scenario("mmred_fenced_fast", "mmred", MMRED_ROWS, ("--arm", "fenced_qfirst", "--fast", "--limit", "4")),
    Scenario("mmred_gated_fast", "mmred", MMRED_ROWS, ("--arm", "gated", "--fast", "--limit", "6")),
    Scenario("mmred_text_only", "mmred", MMRED_ROWS, ("--no-frames", "--limit", "4")),
    Scenario("mmred_evidence_only", "mmred", MMRED_ROWS, ("--unit", "frame", "--limit", "8")),
    Scenario("mmred_twopass_oracle", "mmred", MMRED_ROWS, TWO_PASS + ("--per-qtype", "2")),
    Scenario("mmred_twopass_gate_npz", "mmred", MMRED_ROWS, TWO_PASS + ("--gate-npz", "{gate}", "--limit", "8")),
    Scenario("mmred_kept_from", "mmred", MMRED_ROWS,
             ("--arm", "plain", "--two-pass", "--kept-from", "{kept:mmred_twopass_oracle}", "--limit", "10")),
    Scenario("mmred_twopass_original_fenced", "mmred", MMRED_ROWS,
             TWO_PASS + ("--two-pass-positions", "original", "--two-pass-mask", "fenced", "--qids-file", "{qids}")),
    Scenario("mmred_twopass_reset", "mmred", MMRED_ROWS, TWO_PASS + ("--two-pass-positions", "reset", "--limit", "4")),
    Scenario("mmred_twopass_far_question", "mmred", MMRED_ROWS,
             TWO_PASS + ("--two-pass-positions", "packed-far-question", "--limit", "3")),
    Scenario("mmred_twopass_spread", "mmred", MMRED_ROWS,
             TWO_PASS + ("--two-pass-positions", "spread-adjacent-question", "--limit", "3")),
    Scenario("mmred_plain_constrained", "mmred", MMRED_ROWS,
             ("--arm", "plain", "--per-qtype", "1", "--qtypes", "first_app", "steps_in_room", "who_spend")
             + CONSTRAINED),
    Scenario("mmred_kept_from_constrained", "mmred", MMRED_ROWS,
             ("--arm", "plain", "--two-pass", "--kept-from", "{kept:mmred_twopass_oracle}", "--limit", "6")
             + CONSTRAINED),
    Scenario("video_plain_letters", "vnbench", PLANTED_ROWS, ("--arm", "plain", "--readout", "letters")),
    Scenario("video_plain_generate", "vnbench", PLANTED_ROWS, ("--arm", "plain", "--limit", "4")),
    Scenario("video_fenced_dense_letters", "vnbench", PLANTED_ROWS,
             ("--arm", "fenced_qfirst", "--readout", "letters", "--limit", "3")),
    Scenario("video_fast_gate_npz_letters", "vnbench", PLANTED_ROWS,
             ("--arm", "gated", "--fast", "--gate-npz", "{gate}", "--readout", "letters")),
    Scenario("video_twopass_merged_letters", "vnbench", PLANTED_ROWS,
             TWO_PASS + ("--merge-kept-runs", "--readout", "letters")),
    Scenario("video_twopass_gate_npz", "vnbench", PLANTED_ROWS, TWO_PASS + ("--gate-npz", "{gate}")),
    Scenario("video_kept_from_letters", "vnbench", PLANTED_ROWS,
             ("--arm", "plain", "--two-pass", "--kept-from", "{kept:video_twopass_gate_npz}", "--readout", "letters")),
    Scenario("video_twopass_timestamps_fenced_letters", "vnbench", PLANTED_ROWS,
             TWO_PASS + ("--two-pass-captions", "timestamps", "--two-pass-mask", "fenced", "--readout", "letters")),
    Scenario("video_twopass_timestamps", "vnbench", PLANTED_ROWS,
             TWO_PASS + ("--two-pass-captions", "timestamps", "--limit", "3")),
    Scenario("video_evidence_unit_res", "vnbench", (), ("--unit", "frame", "--res", "lo")),
    Scenario("video_evidence_clip", "vnbench", (), ("--unit", "clip5_d1", "--limit", "3")),
    Scenario("video_text_only_letters", "vnbench", PLANTED_ROWS, ("--no-frames", "--readout", "letters")),
    Scenario("video_qids_missing", "vnbench", PLANTED_ROWS, ("--arm", "plain", "--qids-file", "{qids}")),
    Scenario("video_uniform_frame_set", "vnbench", ("--protocol", "uniform", "--n-frames", "8"),
             ("--arm", "plain", "--frame-set", "native", "--max-pixels", "12544", "--limit", "4")),
)


def write_gate(path: Path, dataset: str, rows: Tuple[str, ...], tmp_root: Path) -> Path:
    """A gate npz in the gate_fit --save-gate shape that keeps about half of `dataset`'s blocks: fixed random
    weights on slot states standardised by a capture of the same rows. (A random model's slot states are nearly
    one vector, so unstandardised random weights give every block the same sign and the gate keeps nothing.)"""
    capture_out = tmp_root / "gate_fit" / dataset
    _golden.run_script(gate_capture.main, [
        "--dataset", dataset, "--data-root", str(tmp_root / dataset), *rows, "--arm", "fenced_qfirst", "--fast",
        "--hs-layers", str(GATE_LEGACY_LAYER), "--output", str(capture_out)])
    states = np.load(_golden.only_run_dir(capture_out) / "capture.npz")["X"][:, 0, :].astype(np.float64)
    weights = np.random.RandomState(0).randn(TINY_HIDDEN)
    np.savez(path, layer=GATE_LEGACY_LAYER, mu=states.mean(axis=0),
             sd=np.maximum(states.std(axis=0), GATE_SD_FLOOR), w=weights, b=0.0)
    return path


def command(scenario: Scenario, tmp_root: Path, eval_csv_of: Dict[str, Path]) -> List[str]:
    """The scenario's full argv: its placeholders resolved, the dataset root and the output dir added."""
    qids = tmp_root / f"qids_{scenario.dataset}.txt"
    flags = []
    for flag in scenario.flags:
        if flag.startswith("{kept:"):
            flag = str(eval_csv_of[flag[len("{kept:"):-1]])
        gate = tmp_root / f"gate_{scenario.dataset}.npz"
        flags.append(flag.replace("{gate}", str(gate)).replace("{qids}", str(qids)))
    # the default budget comes before the scenario's flags, so a scenario can give its own (the last one counts)
    return ["--dataset", scenario.dataset, "--data-root", str(tmp_root / scenario.dataset), *scenario.rows,
            "--max-new-tokens", MAX_NEW_TOKENS, *flags, "--output", str(tmp_root / "out" / scenario.name)]


def test_evaluate_scenarios() -> None:
    model = _golden.tiny_model()
    if model is None:
        return
    failures: List[str] = []
    with tempfile.TemporaryDirectory() as tmp, _golden.tiny_backbone(model):
        tmp_root = Path(tmp)
        _golden.write_mmred_root(tmp_root / "mmred")
        _golden.write_video_root(tmp_root / "vnbench")
        write_gate(tmp_root / "gate_mmred.npz", "mmred", MMRED_ROWS, tmp_root)
        write_gate(tmp_root / "gate_vnbench.npz", "vnbench", PLANTED_ROWS, tmp_root)
        (tmp_root / "qids_mmred.txt").write_text("# five qtypes\n" + "\n".join(MMRED_QIDS) + "\n")
        (tmp_root / "qids_vnbench.txt").write_text("\n".join(VIDEO_QIDS) + "\n")
        eval_csv_of: Dict[str, Path] = {}
        for scenario in SCENARIOS:
            _golden.run_script(evaluate.main, command(scenario, tmp_root, eval_csv_of))
            run_dir = _golden.only_run_dir(tmp_root / "out" / scenario.name)
            eval_csv_of[scenario.name] = run_dir / "eval.csv"
            try:
                _golden.check_golden("evaluate", scenario.name, _golden.run_files(run_dir, RUN_FILES, tmp_root))
            except AssertionError as exc:
                failures.append(str(exc))
                print(f"  [golden MISMATCH] evaluate/{scenario.name}")
    assert not failures, f"{len(failures)} of {len(SCENARIOS)} scenarios differ:\n\n" + "\n\n".join(failures)


if __name__ == "__main__":
    test_evaluate_scenarios()
    print("ALL OK")
