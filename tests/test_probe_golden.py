#!/usr/bin/env python3
"""Characterisation test of the two diagnostics: experiments/probe_attention.py (the attention photograph) and
experiments/probe_hahn.py (the one-frame flip probe). Each main() is run end to end on CPU and every csv / json /
report of the run dir is compared byte for byte with tests/golden/probe/<scenario>/ (tests/_golden.py says how the
runs are made small and repeatable).

Scenarios: the photograph under its four arms (plain, qfirst, fenced, gated) on MMReD fixture rows, with and without
--k-list / --no-block-csv, and under plain / gated on the synthetic VNBench-shaped tree; the flip probe on its three
legacy qtypes (steps_in_room, char_at_frame, n_char_at_frame) under all four arms with the replay / ctrl / perm
controls, and on --gold-set / --max-gold rows; since restructure step R11 also on MMReD's generic pairs
(first_app, who_spend, rooms_visited) and on the video ablation pairs of the synthetic VNBench-shaped tree.
The flip probe renders its MMReD members with the official renderer, so its root holds the official renders of the
legacy qtypes (its canary line in report.txt counts them equal; the generic qtypes' stored frames are noise).

pairs.csv of the flip probe is the R11 contract: the three legacy qtypes must come out rng-identical, and they
did (hahn_all_arms / hahn_gold_set / hahn_max_gold kept every byte of pairs.csv, logits.csv, controls.csv and
report.txt across R11; only their config.json gained the data / backbone flags).

Run: python tests/test_probe_golden.py        (GOLDEN_UPDATE=1 rewrites the goldens)
"""
from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Tuple

_REPO = Path(__file__).resolve().parents[1]
for _path in (str(_REPO), str(_REPO / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import _golden  # noqa: E402
from experiments import probe_attention, probe_hahn  # noqa: E402

PHOTO_FILES = ("config.json", "mass.csv", "block_mass.csv", "samples.csv", "auc.json", "report.txt")
HAHN_FILES = ("config.json", "pairs.csv", "logits.csv", "controls.csv", "report.txt")
FLIP_QTYPES = ("steps_in_room", "char_at_frame", "n_char_at_frame")
GENERIC_QTYPES = ("first_app", "who_spend", "rooms_visited")     # no protocol of their own: the generic pair
RENDERED_ROOT = "mmred_rendered"      # MMReD fixture root with the official renders of FLIP_QTYPES
MMRED_ROWS = ("--config", "seq_len_8")
PLANTED_ROWS = ("--dataset", "vnbench", "--protocol", "planted", "--n-frames", "8")


@dataclass(frozen=True)
class Scenario:
    """One probe command line: which script, which data root (a directory name under the temp dir), its flags."""
    name: str
    main: Callable[[], int]
    files: Tuple[str, ...]
    root: str
    flags: Tuple[str, ...]


SCENARIOS: Tuple[Scenario, ...] = (
    Scenario("photo_mmred_plain", probe_attention.main, PHOTO_FILES, "mmred",
             MMRED_ROWS + ("--qtypes", "steps_in_room", "char_at_frame", "--arm", "plain", "--limit", "2",
                           "--layers", "0", "1", "2")),
    Scenario("photo_mmred_qfirst_klist", probe_attention.main, PHOTO_FILES, "mmred",
             MMRED_ROWS + ("--qtypes", "steps_in_room", "crowd_count", "--k-list", "1", "2", "--arm", "qfirst",
                           "--limit", "1", "--layers", "1", "2")),
    Scenario("photo_mmred_fenced", probe_attention.main, PHOTO_FILES, "mmred",
             MMRED_ROWS + ("--qtypes", "first_app", "who_spend", "--arm", "fenced", "--limit", "2",
                           "--layers", "0", "2")),
    Scenario("photo_mmred_gated", probe_attention.main, PHOTO_FILES, "mmred",
             MMRED_ROWS + ("--arm", "gated", "--limit", "2", "--layers", "1", "--no-block-csv")),
    Scenario("photo_video_plain", probe_attention.main, PHOTO_FILES, "vnbench",
             PLANTED_ROWS + ("--arm", "plain", "--limit", "1", "--layers", "0", "1", "2")),
    Scenario("photo_video_gated_klist", probe_attention.main, PHOTO_FILES, "vnbench",
             PLANTED_ROWS + ("--arm", "gated", "--k-list", "1", "2", "--limit", "1", "--layers", "2")),
    Scenario("hahn_all_arms", probe_hahn.main, HAHN_FILES, RENDERED_ROOT,
             MMRED_ROWS + ("--qtypes",) + FLIP_QTYPES + ("--limit", "2", "--controls", "1", "--arms", "plain",
                                                         "qfirst", "fenced", "gated", "--hs-layers", "1", "2", "3")),
    Scenario("hahn_gold_set", probe_hahn.main, HAHN_FILES, RENDERED_ROOT,
             MMRED_ROWS + ("--qtypes", "steps_in_room", "--gold-set", "1", "2", "--limit", "2", "--controls", "2",
                           "--arms", "plain", "fenced", "--hs-layers", "2")),
    Scenario("hahn_max_gold", probe_hahn.main, HAHN_FILES, RENDERED_ROOT,
             MMRED_ROWS + ("--qtypes", "steps_in_room", "--max-gold", "2", "--limit", "2", "--controls", "0",
                           "--arms", "gated", "--hs-layers", "3", "--seed", "1")),
    Scenario("hahn_generic", probe_hahn.main, HAHN_FILES, RENDERED_ROOT,
             MMRED_ROWS + ("--qtypes",) + GENERIC_QTYPES + ("--limit", "1", "--controls", "1", "--arms", "plain",
                                                            "qfirst", "fenced", "gated", "--hs-layers", "2")),
    Scenario("hahn_video_ablate", probe_hahn.main, HAHN_FILES, "vnbench",
             PLANTED_ROWS + ("--limit", "1", "--controls", "1", "--arms", "plain", "fenced", "gated",
                             "--hs-layers", "1", "3")),
)


def command(scenario: Scenario, tmp_root: Path) -> List[str]:
    return ["--data-root", str(tmp_root / scenario.root), *scenario.flags,
            "--output", str(tmp_root / "out" / scenario.name)]


def test_probe_scenarios() -> None:
    model: Any = _golden.tiny_model()
    if model is None:
        return
    failures: List[str] = []
    with tempfile.TemporaryDirectory() as tmp, _golden.tiny_backbone(model):
        tmp_root = Path(tmp)
        _golden.write_mmred_root(tmp_root / "mmred")
        _golden.write_mmred_root(tmp_root / RENDERED_ROOT, rendered_qtypes=FLIP_QTYPES)
        _golden.write_video_root(tmp_root / "vnbench")
        for scenario in SCENARIOS:
            _golden.run_script(scenario.main, command(scenario, tmp_root))
            run_dir = _golden.only_run_dir(tmp_root / "out" / scenario.name)
            try:
                _golden.check_golden("probe", scenario.name, _golden.run_files(run_dir, scenario.files, tmp_root))
            except AssertionError as exc:
                failures.append(str(exc))
                print(f"  [golden MISMATCH] probe/{scenario.name}")
    assert not failures, f"{len(failures)} of {len(SCENARIOS)} scenarios differ:\n\n" + "\n\n".join(failures)


if __name__ == "__main__":
    test_probe_scenarios()
    print("ALL OK")
