"""Shared pieces of the characterisation ("golden") tests: tests/test_evaluate_golden.py, test_capture_golden.py,
test_probe_golden.py. Each test runs a script's own main() end to end on CPU and compares every file of the run dir,
byte for byte, with the copy stored under tests/golden/<test>/<scenario>/ (a .json file: equal as parsed JSON, so
the order of an object's keys is free — restructure step R6 regrouped the command-line flags that config.json lists).
They pin what the scripts WRITE, so a refactor is proven by "goldens unchanged" instead of by reading the diff
(outputs/restructure/CAMPAIGN_BRIEF.md, R2).

What makes the runs small and repeatable:
  * the backbone is the tiny randomly initialised Qwen2.5-VL of tests/test_fastpath.py::_tiny (3 layers, hidden 64,
    float32, seed 0) behind the real processor, handed to the scripts by replacing core.backbones.base.load_runtime
    (every script reaches the model through that one function); one torch thread, so sums are taken in one order;
  * the data are two synthetic roots written into a temp dir: 28 real rows of official MMReD seq_len_8 test
    (tests/golden/fixtures/, 4 rows of 7 qtypes) with 112 px noise frames (the official renders for the qtypes the
    flip probe re-renders), and a 6-question VNBench-shaped tree (2 haystacks x 3 tasks, 112 px noise frames);
  * the text files are normalised only where they carry the temp dir, the repo path or a run-dir timestamp, and
    config.json's git_sha / git_dirty (the commit of the code that ran) are masked.

Regenerate after an INTENDED change of behaviour: GOLDEN_UPDATE=1 python tests/test_<x>_golden.py, then read the
git diff of tests/golden/ and say in the commit why each file moved. The goldens are floats printed to 3-6 digits by
one torch build on one CPU family (the cpu-amd partition); a mismatch that is only a last printed digit on another
machine is the machine, not the code.
"""
from __future__ import annotations

import contextlib
import difflib
import hashlib
import io
import json
import os
import re
import sys
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image

_REPO = Path(__file__).resolve().parents[1]
for _path in (str(_REPO), str(_REPO / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from core.backbones import base as bb  # noqa: E402
from core.constants import MODEL_ID  # noqa: E402
from core.data.video_prep import plan_units  # noqa: E402
from core.data.videoqa import POOL, UNITS_DIR, evidence_times, pool_times  # noqa: E402

GOLDEN_DIR = _REPO / "tests" / "golden"
FIXTURE_ROWS = GOLDEN_DIR / "fixtures" / "mmred_seq_len_8_test.json"
UPDATE = os.environ.get("GOLDEN_UPDATE") == "1"
FRAME_SIDE = 112                       # px: 16 image tokens per frame on Qwen2.5-VL (8 x 8 patches, merged 2 x 2)
MMRED_SPLIT = "seq_len_8_test"
VIDEO_DURATION = 40.0                  # s: planted margin at N = 8 is 2.5 s, so every needle below has fillers
VIDEO_HAYSTACKS = ("hay01", "hay02")
VIDEO_NEEDLES = {"ret_edit1": (7,), "ord_edit1": (3, 12, 21, 30), "cnt_edit1": (5, 18)}   # task -> needle starts (s)
STAMP = re.compile(r"\d{8}_\d{6}")     # the run-dir timestamp every script puts in front of its run dir
GIT_KEYS = ("git_sha", "git_dirty")    # config.json: the commit of the code that ran (experiments/_common.py)
GIT_MASK = "<GIT>"


# ------------------------------------------------------------------ synthetic data roots

def noise_image(key: str, side: int = FRAME_SIDE) -> Image.Image:
    """A side x side RGB noise image that depends only on `key` (crc32-seeded, so it is the same on every run)."""
    rng = np.random.RandomState(zlib.crc32(key.encode("utf-8")))
    return Image.fromarray(rng.randint(0, 256, size=(side, side, 3), dtype=np.uint8))


def write_mmred_root(root: Path, rendered_qtypes: Sequence[str] = ()) -> Path:
    """An official-MMReD-shaped root holding the fixture rows as seq_len_8 test: json/ + images/<split>/<qid>/.
    Frames are noise except for `rendered_qtypes`, whose rows get the official 512 px renders (the flip probe
    compares its own renders with the stored ones)."""
    from core.mmred import as_sequence, render_sequence, states

    rows = json.loads(FIXTURE_ROWS.read_text(encoding="utf-8"))
    (root / "json").mkdir(parents=True)
    (root / "json" / f"{MMRED_SPLIT}.json").write_text(json.dumps(rows), encoding="utf-8")
    for row in rows:
        frame_dir = root / "images" / MMRED_SPLIT / str(row["qid"])
        if row["qtype"] in rendered_qtypes:
            render_sequence(as_sequence(states(row)), frame_dir)
            continue
        frame_dir.mkdir(parents=True)
        for index in range(len(row["sequence"])):
            noise_image(f"{row['qid']}/{index}").save(frame_dir / f"frame_{index + 1:04d}.png")
    return root


def video_rows() -> List[Dict[str, Any]]:
    """Six VNBench-shaped rows: per haystack one retrieval (k = 1), one ordering (k = 4) and one counting (k = 2)
    question, each with its own video id (as on VNBench) and the haystack as the held-out group."""
    rows = []
    for hay_index, haystack in enumerate(VIDEO_HAYSTACKS):
        for task_index, (task, needles) in enumerate(VIDEO_NEEDLES.items()):
            answer_index = (hay_index + task_index) % 4
            qid = f"{haystack}_{task}"
            rows.append({"qid": qid, "video_id": qid, "video_path": f"videos/{qid}.mp4",
                         "question": f"Synthetic question about {task}?",
                         "choices": [f"{letter}. option {letter.lower()}" for letter in "ABCD"],
                         "answer": "ABCD"[answer_index], "answer_index": answer_index, "qtype": task,
                         "task_name": task, "source": haystack, "duration": None, "evidence_kind": "ranges",
                         "evidence": [[float(t), float(t) + 1.0] for t in needles], "meta": {"haystack": haystack}})
    return rows


def write_video_root(root: Path) -> Path:
    """The tree core.data.videoqa reads for the rows of video_rows(): json/test.json, pool_native/ (POOL frames per
    video), evidence_native/ (one frame per needle) and units_native/ (the stored evidence units), noise frames."""
    rows = video_rows()
    (root / "json").mkdir(parents=True)
    (root / "json" / "test.json").write_text(json.dumps(rows), encoding="utf-8")
    for row in rows:
        qid = row["qid"]
        intervals = [tuple(interval) for interval in row["evidence"]]
        pool_dir = root / "pool_native" / row["video_id"]
        pool_dir.mkdir(parents=True)
        (pool_dir / "times.json").write_text(json.dumps(
            {"video_id": row["video_id"], "duration": VIDEO_DURATION, "times": pool_times(VIDEO_DURATION, POOL)}))
        for index in range(POOL):
            noise_image(f"{qid}/pool/{index}").save(pool_dir / f"frame_{index + 1:04d}.jpg")
        evidence_dir = root / "evidence_native" / qid
        evidence_dir.mkdir(parents=True)
        (evidence_dir / "times.json").write_text(json.dumps(
            {"qid": qid, "times": evidence_times(intervals, VIDEO_DURATION)}))
        for index in range(len(intervals)):
            noise_image(f"{qid}/evidence/{index}").save(evidence_dir / f"frame_{index + 1:04d}.jpg")
        units = plan_units(qid, intervals, VIDEO_DURATION)
        units_dir = root / UNITS_DIR / qid
        units_dir.mkdir(parents=True)
        (units_dir / "units.json").write_text(json.dumps(units))
        for unit in units["units"]:
            (units_dir / unit["uid"]).mkdir()
            for index in range(len(unit["offsets"])):
                noise_image(f"{qid}/{unit['uid']}/{index}").save(units_dir / unit["uid"] / f"frame_{index + 1:02d}.jpg")
    return root


# ------------------------------------------------------------------ the tiny backbone

def tiny_model() -> Optional[Any]:
    """The tiny random Qwen2.5-VL of tests/test_fastpath.py (None when its config / processor are not cached)."""
    from test_fastpath import _tiny

    pair = _tiny()
    return None if pair is None else pair[0]


@contextlib.contextmanager
def tiny_backbone(model: Any) -> Iterator[None]:
    """While active, core.backbones.base.load_runtime returns `model` behind a FRESH processor (the scripts set
    resolution knobs on the processor they are given), and torch runs on one thread."""
    from transformers import AutoProcessor

    def load_runtime(spec: Any, **_kwargs: Any) -> Any:
        processor = AutoProcessor.from_pretrained(MODEL_ID, use_fast=False)
        return bb.ModelRuntime(model_name=str(spec.model_id), processor=processor, model=model, spec=spec)

    original = bb.load_runtime
    threads = torch.get_num_threads()
    bb.load_runtime = load_runtime
    torch.set_num_threads(1)
    try:
        yield
    finally:
        bb.load_runtime = original
        torch.set_num_threads(threads)


def run_script(main: Callable[[], int], argv: Sequence[str]) -> None:
    """Call a script's main() with `argv` as its command line; its stdout is dropped (the run dir is the record)."""
    saved_argv = sys.argv
    sys.argv = ["golden"] + [str(arg) for arg in argv]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            code = main()
    finally:
        sys.argv = saved_argv
    assert code == 0, f"main() returned {code} for {list(argv)}"


def only_run_dir(output: Path) -> Path:
    """The one run dir a script made under its --output."""
    made = [path for path in output.iterdir() if path.is_dir()]
    assert len(made) == 1, f"expected one run dir under {output}, found {[path.name for path in made]}"
    return made[0]


# ------------------------------------------------------------------ comparison

def normalise(text: str, tmp_root: Path) -> str:
    """Run-dir text with the three things that legitimately differ between runs replaced: the temp dir, the repo
    path, and run-dir timestamps."""
    text = text.replace(str(tmp_root), "<TMP>").replace(str(_REPO), "<REPO>")
    return STAMP.sub("<STAMP>", text)


def mask_git(config_text: str) -> str:
    """config.json with the commit keys masked: they change with every commit, the run does not."""
    config = json.loads(config_text)
    for key in GIT_KEYS:
        if key in config:
            config[key] = GIT_MASK
    return json.dumps(config, indent=1)


def npz_digest(path: Path) -> str:
    """One line per array of an npz: name, dtype, shape and the sha256 of its bytes (a text stand-in for a golden)."""
    lines = []
    with np.load(path) as arrays:
        for name in sorted(arrays.files):
            array = arrays[name]
            digest = hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
            lines.append(f"{name} {array.dtype} {list(array.shape)} {digest}")
    return "\n".join(lines) + "\n"


def run_files(run_dir: Path, names: Sequence[str], tmp_root: Path) -> Dict[str, str]:
    """{file name: normalised text} for the named files of a run dir; an .npz is replaced by its digest."""
    files = {}
    for name in names:
        path = run_dir / name
        assert path.exists(), f"{run_dir.name} has no {name}; it holds {sorted(p.name for p in run_dir.iterdir())}"
        if name.endswith(".npz"):
            files[name + ".digest"] = npz_digest(path)
        else:
            files[name] = normalise(path.read_text(encoding="utf-8"), tmp_root)
    if "config.json" in files:
        files["config.json"] = mask_git(files["config.json"])
    return files


def same_content(name: str, produced: str, golden: str) -> bool:
    """Byte equality, except for a .json file: its parsed value (key order is not content; list order is)."""
    if name.endswith(".json"):
        return json.loads(produced) == json.loads(golden)
    return produced == golden


def check_golden(test: str, scenario: str, files: Dict[str, str]) -> None:
    """Compare `files` with tests/golden/<test>/<scenario>/ (same_content; GOLDEN_UPDATE=1 writes them instead).
    A mismatch raises with the head of the unified diff; a missing or extra golden file is a mismatch too."""
    golden = GOLDEN_DIR / test / scenario
    if UPDATE:
        golden.mkdir(parents=True, exist_ok=True)
        for stale in golden.iterdir():
            if stale.name not in files:
                stale.unlink()
        for name, text in files.items():
            (golden / name).write_text(text, encoding="utf-8")
        print(f"  [golden written] {test}/{scenario}: {sorted(files)}")
        return
    assert golden.is_dir(), f"no golden for {test}/{scenario}; create it with GOLDEN_UPDATE=1"
    stored = {path.name for path in golden.iterdir()}
    assert stored == set(files), f"{test}/{scenario}: golden files {sorted(stored)} != produced {sorted(files)}"
    for name, text in sorted(files.items()):
        want = (golden / name).read_text(encoding="utf-8")
        if not same_content(name, text, want):
            diff = list(difflib.unified_diff(want.splitlines(), text.splitlines(), "golden", "produced", lineterm="", n=1))
            raise AssertionError(f"{test}/{scenario}/{name} differs from its golden:\n" + "\n".join(diff[:40]))
    print(f"  [golden ok] {test}/{scenario}: {len(files)} files")
