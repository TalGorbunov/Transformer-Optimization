"""CPU tests for the frame selectors outside evaluate.py (experiments/select_frames.py, gate_folds.py,
_gate_common.py; MECHANISM cells C1 and B2). What they pin:

  * gate_folds.deal_folds is gate_fit.py's --folds rule; every group is held out by exactly one fold.
  * _gate_common.load_capture groups a capture's frames into rows and finds the one finished run under a root.
  * the gate selector IS core.method.LinearGate on the stored states: equal to the rule written out, and to the
    gate called chunk by chunk as the batched scan calls it; --folds-dir gives a row the gate that never saw its
    group and refuses a group no fold (or more than one) holds out.
  * the kept files are what evaluate.py --kept-from reads (core.method.load_kept_sets round trip).
  * siglip: top-k with ties to the earlier frame; k = evidence leaves unlabelled rows out; the text path through the
    checkpoint's tokenizer.json (lower-cased, punctuation removed, </s>, padded to 64) and scores that do not
    depend on the batch size (a tiny random SigLIP; skipped when the checkpoint's files are not cached).

Run: python tests/test_select_frames.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
for _path in (str(_REPO), str(_REPO / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from core.method import LinearGate, load_gate, load_kept_sets  # noqa: E402
from experiments import select_frames  # noqa: E402
from experiments._gate_common import load_capture, single_run_dir  # noqa: E402
from experiments.gate_folds import GATE_NAME, TRAIN_GROUPS_NAME, deal_folds  # noqa: E402

HIDDEN = 8
LAYERS = (12, 20)                    # legacy layer numbers of the synthetic capture
GATE_LAYER = 20
ROW_FRAMES = (4, 6, 3, 5, 4, 6)      # frames per synthetic row
ROW_GROUPS = ("va", "vb", "va", "vc", "vd", "ve")


def exit_message(call: Any, *args: Any) -> str:
    try:
        call(*args)
    except SystemExit as exc:
        return str(exc)
    raise AssertionError("expected SystemExit")


def write_capture(run_dir: Path, seed: int = 0) -> Dict[str, np.ndarray]:
    """A synthetic gate_capture run: ROW_FRAMES rows, two layers, float16 states that came from bf16 (as the
    model's do: float16 holds every bf16 value of this size exactly)."""
    torch.manual_seed(seed)
    qids, groups, frames, labels = [], [], [], []
    for row, (n_frames, group) in enumerate(zip(ROW_FRAMES, ROW_GROUPS)):
        for frame in range(n_frames):
            qids.append(f"q{row}")
            groups.append(group)
            frames.append(frame)
            labels.append(int(frame in (0, 2)))
    states = torch.randn(len(qids), len(LAYERS), HIDDEN).to(torch.bfloat16)
    assert torch.equal(states.to(torch.float16).to(torch.bfloat16), states)
    arrays = {"X": states.to(torch.float16).numpy(), "qid": np.array(qids), "group": np.array(groups),
              "frame": np.array(frames), "is_evid": np.array(labels), "layers": np.array(LAYERS)}
    run_dir.mkdir(parents=True)
    np.savez_compressed(run_dir / "capture.npz", **arrays)
    return arrays


def write_gate(path: Path, seed: int) -> None:
    rng = np.random.RandomState(seed)
    np.savez(path, layer=GATE_LAYER, mu=rng.randn(HIDDEN).astype(np.float32),
             sd=(np.abs(rng.randn(HIDDEN)) + 0.5).astype(np.float32), w=rng.randn(HIDDEN).astype(np.float32),
             b=np.float32(0.1))


def rule_written_out(gate_path: Path, states: np.ndarray) -> List[bool]:
    gate = np.load(gate_path)
    scores = ((states.astype(np.float32) - gate["mu"]) / gate["sd"]) @ gate["w"] + gate["b"]
    return (torch.from_numpy(scores) > 0).tolist()


def test_deal_folds() -> None:
    groups = [f"video{index % 23}" for index in range(200)]
    dealt = deal_folds(groups, 5, seed=3)
    assert sorted(group for fold in dealt for group in fold) == sorted(set(groups)), "each group in exactly one fold"
    assert max(len(fold) for fold in dealt) - min(len(fold) for fold in dealt) <= 1
    unique = np.unique(np.asarray(groups))               # gate_fit.py --folds, written out
    np.random.RandomState(3).shuffle(unique)
    assert dealt == [[group for index, group in enumerate(unique.tolist()) if index % 5 == fold] for fold in range(5)]
    assert deal_folds(groups, 5, seed=4) != dealt and deal_folds(list(reversed(groups)), 5, seed=3) == dealt


def test_load_capture() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "cell"
        arrays = write_capture(root / "20260101_000000_1")
        capture = load_capture(root)                     # the output root: one finished run under it
        assert capture.run_dir == root / "20260101_000000_1" and capture.layers == list(LAYERS)
        assert [(row.qid, row.group, row.n_frames) for row in capture.rows] == [
            (f"q{index}", group, n_frames) for index, (n_frames, group) in enumerate(zip(ROW_FRAMES, ROW_GROUPS))]
        assert [row.first for row in capture.rows] == np.cumsum((0,) + ROW_FRAMES[:-1]).tolist()
        assert capture.states.shape == arrays["X"].shape and capture.is_evidence.dtype == bool
        assert load_capture(capture.run_dir).run_dir == capture.run_dir
        (root / "unfinished").mkdir()                    # a run dir without capture.npz does not count
        assert single_run_dir(root, "capture.npz") == capture.run_dir
        write_capture(root / "20260102_000000_2")
        assert "expected one run dir" in exit_message(load_capture, root)
        shuffled = dict(arrays, frame=arrays["frame"][::-1].copy())
        (root / "bad").mkdir()
        np.savez_compressed(root / "bad" / "capture.npz", **shuffled)
        assert "are not 0.." in exit_message(load_capture, root / "bad")


def test_gate_selector_is_linear_gate() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        arrays = write_capture(Path(tmp) / "run")
        gate_path = Path(tmp) / "gate.npz"
        write_gate(gate_path, seed=1)
        capture = load_capture(Path(tmp) / "run")
        rows = select_frames.select_by_gate(capture, gate_path, None)
        gate, modules = load_gate(gate_path)
        assert isinstance(gate, LinearGate) and modules == [GATE_LAYER - 1]
        layer_states = arrays["X"][:, LAYERS.index(GATE_LAYER)]
        kept_any, dropped_any = False, False
        for row, captured in zip(rows, capture.rows):
            states = layer_states[captured.first:captured.first + captured.n_frames]
            assert row.keep == rule_written_out(gate_path, states), row.qid
            chunked: List[bool] = []                     # the batched scan calls the gate once per chunk of blocks
            for first in range(0, captured.n_frames, 2):
                chunk = torch.from_numpy(states[first:first + 2]).to(torch.bfloat16)
                chunked += gate({gate.module: chunk}, first)
            assert chunked == row.keep, "float16 on disk == the bf16 states the scan hands the gate"
            assert row.evidence == frozenset({0, 2}) and row.source == "gate.npz"
            kept_any, dropped_any = kept_any or any(row.keep), dropped_any or not all(row.keep)
        assert kept_any and dropped_any, "the synthetic gate must keep some frames and drop some"
        other_layer = Path(tmp) / "gate_L7.npz"
        np.savez(other_layer, **{**dict(np.load(gate_path)), "layer": 7})
        assert "reads layer 7" in exit_message(select_frames.select_by_gate, capture, other_layer, None)


def test_fold_gates() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        write_capture(Path(tmp) / "run")
        capture = load_capture(Path(tmp) / "run")
        folds_dir = Path(tmp) / "folds"
        folds_dir.mkdir()
        dealt = deal_folds(ROW_GROUPS, 3, seed=0)
        for fold in range(3):
            train = [group for other in range(3) if other != fold for group in dealt[other]]
            (folds_dir / TRAIN_GROUPS_NAME.format(fold=fold)).write_text("# header\n" + "\n".join(train) + "\n")
        assert "is missing" in exit_message(select_frames.select_by_gate, capture, None, folds_dir)
        for fold in range(3):
            write_gate(folds_dir / GATE_NAME.format(fold=fold), seed=10 + fold)
        rows = select_frames.select_by_gate(capture, None, folds_dir)
        fold_of_group = {group: fold for fold in range(3) for group in dealt[fold]}
        for row, captured in zip(rows, capture.rows):
            gate_path = folds_dir / GATE_NAME.format(fold=fold_of_group[captured.group])
            assert row.source == gate_path.name, "a row is read by the gate that never saw its group"
            single = select_frames.select_by_gate(capture, gate_path, None)
            assert row.keep == next(other.keep for other in single if other.qid == row.qid)
        assert len({row.source for row in rows}) == 3
        (folds_dir / TRAIN_GROUPS_NAME.format(fold=0)).write_text("\n".join(sorted(set(ROW_GROUPS))) + "\n")
        message = exit_message(select_frames.select_by_gate, capture, None, folds_dir)
        assert "is held out by 0 folds" in message, message
        assert "not a gate_folds.py directory" in exit_message(select_frames.fold_gates, Path(tmp))


def test_top_k_and_kept_files() -> None:
    assert select_frames.top_k([0.1, 0.9, 0.9, 0.3], 2) == [False, True, True, False]
    assert select_frames.top_k([0.5, 0.5, 0.5], 1) == [True, False, False], "a tie goes to the earlier frame"
    assert select_frames.top_k([0.2, 0.1], 5) == [True, True] and select_frames.top_k([0.2, 0.1], 0) == [False, False]
    records = [{"qid": "a", "evidence": "1 3", "labelled": "1", "scores": "0.1000 0.4000 0.3000 0.2000"},
               {"qid": "b", "evidence": "", "labelled": "0", "scores": "0.9000 0.1000 0.5000"},
               {"qid": "c", "evidence": "", "labelled": "1", "scores": "0.9000 0.1000"}]
    by_evidence = select_frames.kept_rows_of_scores(records, select_frames.EVIDENCE_K)
    assert [(row.qid, row.keep) for row in by_evidence] == [("a", [False, True, True, False]), ("c", [False, False])]
    by_two = select_frames.kept_rows_of_scores(records, "2")
    assert [row.keep for row in by_two] == [[False, True, True, False], [True, False, True], [True, True]]
    assert by_two[1].evidence is None and by_two[0].source == "siglip_k2"
    assert "positive numbers" in exit_message(select_frames.check_k_names, ["4", "0"])
    select_frames.check_k_names(["evidence", "4", "8"])
    line = select_frames.quality_line("kept", by_evidence)
    assert "exact set 1/2" in line and "mean fp 0.50" in line and "mean fn 0.50" in line, line
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kept_k2.csv"
        select_frames.write_kept(path, by_two)
        assert load_kept_sets([path]) == {"a": [1, 2], "b": [0, 2], "c": [0, 1]}, "what evaluate --kept-from reads"


def run_main(argv: Sequence[str]) -> int:
    saved = list(sys.argv)
    sys.argv = ["select_frames.py", *argv]
    try:
        return select_frames.main()
    finally:
        sys.argv[:] = saved


def test_gate_main_writes_a_run_dir() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        write_capture(Path(tmp) / "capture" / "20260101_000000_1")
        gate_path = Path(tmp) / "gate.npz"
        write_gate(gate_path, seed=1)
        output = Path(tmp) / "select"
        assert run_main(["gate", "--capture", str(Path(tmp) / "capture"), "--gate-npz", str(gate_path),
                         "--output", str(output)]) == 0
        run_dir = single_run_dir(output, "kept.csv")
        config = json.loads((run_dir / "config.json").read_text())
        assert config["selector"] == "gate" and config["capture_run"].endswith("20260101_000000_1")
        assert "git_sha" in config and "run" not in config
        kept = load_kept_sets([run_dir / "kept.csv"])
        expected = select_frames.select_by_gate(load_capture(Path(tmp) / "capture"), gate_path, None)
        assert kept == {row.qid: [index for index, flag in enumerate(row.keep) if flag] for row in expected}
        assert (run_dir / "report.txt").read_text().startswith("gate selector on")
        assert "not both" in exit_message(run_main, ["gate", "--capture", str(Path(tmp) / "capture"),
                                                     "--output", str(output)])


def tiny_siglip() -> Any:
    """A SiglipScorer around a tiny random SigLIP with the cached checkpoint's tokenizer and image processor, or
    None when those files are not in the HF cache."""
    try:
        from huggingface_hub import hf_hub_download
        from transformers import AutoImageProcessor, PreTrainedTokenizerFast, SiglipConfig, SiglipModel

        tokenizer_file = hf_hub_download(select_frames.SIGLIP_MODEL, "tokenizer.json")
        image_processor = AutoImageProcessor.from_pretrained(select_frames.SIGLIP_MODEL)
    except Exception as exc:
        print(f"  [skip] {select_frames.SIGLIP_MODEL} is not cached: {type(exc).__name__}")
        return None
    tower = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2}
    config = SiglipConfig(text_config={**tower, "vocab_size": 32000, "max_position_embeddings": 64},
                          vision_config={**tower, "image_size": 224, "patch_size": 16})
    torch.manual_seed(0)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_file, eos_token="</s>", pad_token="</s>",
                                        unk_token="<unk>", model_max_length=select_frames.SIGLIP_TEXT_TOKENS)
    return select_frames.SiglipScorer(SiglipModel(config).eval(), tokenizer, image_processor, torch.device("cpu"), 2)


def test_siglip_scores() -> None:
    from dataclasses import replace

    from PIL import Image

    scorer = tiny_siglip()
    if scorer is None:
        return
    encoded = scorer.tokenizer(["How many Cats, are there?"], padding="max_length", truncation=True,
                               max_length=select_frames.SIGLIP_TEXT_TOKENS)["input_ids"][0]
    plain = scorer.tokenizer(["how many cats are there"], padding="max_length", truncation=True,
                             max_length=select_frames.SIGLIP_TEXT_TOKENS)["input_ids"][0]
    assert encoded == plain, "SigLIP's canonical text: lower case, no punctuation"
    assert len(encoded) == 64 and encoded[-1] == 1 and encoded.index(1) < 12, "</s> closes the text and pads it"
    rng = np.random.RandomState(0)
    images = [Image.fromarray(rng.randint(0, 255, (48, 64, 3), dtype=np.uint8)) for _ in range(4)]
    images.append(images[1].copy())
    scores = select_frames.frame_scores(scorer, "how many cats are there", images)
    assert len(scores) == 5 and all(-1.0 <= score <= 1.0 for score in scores)
    assert abs(scores[1] - scores[4]) < 1e-6, "the same image scores the same wherever it sits in a batch"
    whole = select_frames.frame_scores(replace(scorer, batch_size=64), "how many cats are there", images)
    assert max(abs(a - b) for a, b in zip(scores, whole)) < 1e-5, "scores do not depend on the batch size"
    other = select_frames.frame_scores(scorer, "a red car on the street", images)
    assert max(abs(a - b) for a, b in zip(scores, other)) > 1e-4, "the question enters the score"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("ALL OK")
