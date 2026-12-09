#!/usr/bin/env python3
"""Which reading of an attention row is the model's own? The direct check behind restructure step R10
(outputs/restructure/STATE.md, Tal's decision of 2026-12-09).

R10's A/B (sbatch/parity_attention.sbatch, job 345454) found the legacy reading and core.attention's reading of the
same rows apart by up to 2e-2 in two heads of decoder layer 27 (h7, h9), over the plan's 2e-3 rule. This script puts
both next to what the model computes. One forward per row, so no run-to-run difference enters; at the answer row of
every chosen layer and head, four readings of the same softmax row, as the mass on each group of keys (evidence
frames, filler frames, everything else):

  a  legacy: experiments/_diag_common.QKCapture + row_attention (q_proj / k_proj hooks, the M-RoPE rotation redone
     on float32 copies, float32 dot product and softmax)
  b  core.attention.AttentionRows (the rotated tensors the kernel receives, float32 dot product and softmax)
  e  the eager formula on the kernel's tensors (transformers' eager_attention_forward: dot product in the model's
     dtype, softmax in float32), i.e. what output_attentions would return
  k  the sdpa kernel itself: the stock kernel is called a second time with the same query and key and the values
     replaced by indicators (channel 0 = the keys outside every frame, channel 1 + t = frame t), so its output at
     the answer row IS the mass per channel in the model's own arithmetic. A channel is one bf16 number (rounding
     <= 0.4 % of its value): evid and nonevid are sums of small per-frame channels; `other` is one number near 0.9
     (bf16 spacing 0.004) and is reported, not used for the verdict.

The verdict is sbatch/lib/attention_reference_summary.py's (CPU), by the rule written in STATE.md before the run.

Runs on the tree BEFORE R10 only: it needs both readings in one process, and R10 removes the legacy one from
experiments/ (it stays in legacy/v3). Plain arm, video rows (the A/B's cell: VNBench planted N=64).
Outputs (run dir): reference.csv (qid, qtype, layer, head, group, a, b, e, k), config.json.
Usage:
  python sbatch/lib/attention_reference.py --dataset vnbench --data-root data/vnbench --protocol planted \\
      --n-frames 64 --max-pixels 151200 --limit 20 --output outputs/restructure/attention_reference
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from transformers.integrations.sdpa_attention import repeat_kv  # noqa: E402
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402

from core.attention import SDPA, AttentionRows  # noqa: E402
from core.backbones import base as bb  # noqa: E402
from core.backbones.runtime import get_layers  # noqa: E402
from core.method import dense_forward, make_reader  # noqa: E402
from experiments._common import (add_data_args, add_model_args, add_row_args, job_tag, load_model,  # noqa: E402
                                 new_run_dir, resolve_backbone, resolve_data, write_config)
from experiments._diag_common import QKCapture, attention_dims, block_masses, row_attention  # noqa: E402
from experiments.probe_attention import PhotoItem, encode_item, video_items  # noqa: E402

COLUMNS = ("qid", "qtype", "layer", "head", "group", "a", "b", "e", "k")
GROUPS = ("evid", "nonevid", "other")
OTHER_CHANNEL = 0                   # indicator channel of the keys outside every frame; frame t is channel 1 + t
PLAIN_LAYOUT = "paper"              # the plain arm's layout (images, then the question)
DEFAULT_LAYERS = (12, 16, 20, 24, 27)      # the photograph's decoder modules, as in the A/B

Block = Tuple[int, int]


def eager_row(module: Any, query: torch.Tensor, key: torch.Tensor, attention_mask: Optional[torch.Tensor],
              scaling: Optional[float]) -> torch.Tensor:
    """[heads, keys] float32 weights of the LAST query row by transformers' eager formula: the dot product and the
    scaling in the model's dtype, an additive mask row when the layer got one, the softmax in float32. The last
    row sees every key, so no causal mask is needed."""
    keys = repeat_kv(key, int(getattr(module, "num_key_value_groups", 1)))[0]          # [heads, keys, dim]
    scale = float(scaling) if scaling is not None else float(query.shape[-1]) ** -0.5
    scores = torch.matmul(query[0, :, -1:], keys.transpose(1, 2))[:, 0] * scale        # [heads, keys], model dtype
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            raise RuntimeError("eager_row adds an additive mask row; this layer got a boolean mask")
        scores = scores + attention_mask[0, :, -1, :int(keys.shape[1])]
    return torch.softmax(scores, dim=-1, dtype=torch.float32)


class KernelReference:
    """Context manager: while active, each sdpa call of the chosen decoder layers is also read as `e` and `k` of the
    module docstring, at the last query row. Call start_row(blocks) before every forward.

    Enter it BEFORE AttentionRows: the indicator call then goes to the stock kernel and not through AttentionRows'
    recorder, which allows one kernel call per layer and forward."""

    def __init__(self, layers: Any, capture_layers: Sequence[int]) -> None:
        self._layer_of_module = {id(layers[layer].self_attn): int(layer) for layer in capture_layers}
        self._blocks: List[Block] = []
        self._indicator: Optional[torch.Tensor] = None
        self._stock_kernel: Optional[Callable[..., Any]] = None
        self._had_local_override = False
        self.eager: Dict[int, torch.Tensor] = {}       # layer -> [heads, keys] float32
        self.kernel: Dict[int, torch.Tensor] = {}      # layer -> [heads, 1 + frames] float32
        self.masked_calls = 0                          # captured calls that carried a mask (flash is then not used)

    def start_row(self, blocks: Sequence[Block]) -> None:
        """Forget the last row's readings and take the next row's frame blocks (key spans)."""
        self._blocks = list(blocks)
        self._indicator = None
        self.eager.clear()
        self.kernel.clear()

    def _indicator_values(self, value: torch.Tensor) -> torch.Tensor:
        """A tensor shaped like the kernel's values with one 1 per key: in channel OTHER_CHANNEL, or in channel
        1 + t inside frame t's span. It keeps the values' last dimension so the kernel picks the same backend
        (flash needs query, key and value to share it)."""
        if self._indicator is None or self._indicator.shape != value.shape:
            if 1 + len(self._blocks) > int(value.shape[-1]):
                raise RuntimeError(f"{len(self._blocks)} frames + 1 do not fit the {int(value.shape[-1])} channels "
                                   "of a head")
            indicator = torch.zeros_like(value)
            indicator[..., OTHER_CHANNEL] = 1
            for frame, (start, stop) in enumerate(self._blocks):
                indicator[:, :, start:stop, OTHER_CHANNEL] = 0
                indicator[:, :, start:stop, 1 + frame] = 1
            self._indicator = indicator
        return self._indicator

    def __enter__(self) -> "KernelReference":
        stock_kernel = ALL_ATTENTION_FUNCTIONS[SDPA]
        self._stock_kernel = stock_kernel
        self._had_local_override = stock_kernel is not type(ALL_ATTENTION_FUNCTIONS)._global_mapping[SDPA]

        def measuring_kernel(module: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                             attention_mask: Optional[torch.Tensor] = None, **kwargs: Any) -> Any:
            layer = self._layer_of_module.get(id(module))
            if layer is not None:
                self.masked_calls += int(attention_mask is not None)
                self.eager[layer] = eager_row(module, query, key, attention_mask, kwargs.get("scaling")).detach()
                channels, _ = stock_kernel(module, query, key, self._indicator_values(value), attention_mask,
                                           **kwargs)                       # [batch, queries, heads, channels]
                self.kernel[layer] = channels[0, -1, :, :1 + len(self._blocks)].float().detach()
            return stock_kernel(module, query, key, value, attention_mask, **kwargs)

        ALL_ATTENTION_FUNCTIONS[SDPA] = measuring_kernel
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self._had_local_override:
            ALL_ATTENTION_FUNCTIONS[SDPA] = self._stock_kernel
        else:
            del ALL_ATTENTION_FUNCTIONS[SDPA]


@dataclass(frozen=True)
class Readings:
    """The loaded model and the three captures of one run."""
    runtime: Any
    reader: Any
    backbone: Any
    special_ids: Any
    decoder_layers: Any
    dims: Dict[str, Any]
    capture_layers: List[int]
    legacy: QKCapture
    rows: AttentionRows
    reference: KernelReference
    max_seq_tokens: int


def group_masses(per_frame: np.ndarray, is_evidence: np.ndarray, other: Optional[np.ndarray] = None) -> np.ndarray:
    """[heads, 3] masses in GROUPS order from [heads, frames]; `other` defaults to the photograph's
    1 - evid - nonevid."""
    evid = per_frame[:, is_evidence].sum(1)
    nonevid = per_frame[:, ~is_evidence].sum(1)
    rest = 1.0 - evid - nonevid if other is None else other
    return np.stack([evid, nonevid, rest], axis=1)


def layer_readings(readings: Readings, layer: int, answer_row: int, blocks: Sequence[Block],
                   is_evidence: np.ndarray) -> Dict[str, np.ndarray]:
    """Reading name (a, b, e, k) -> [heads, 3] group masses at one layer, from the forward that just ran."""
    legacy_weights = row_attention(readings.legacy, readings.decoder_layers, layer, answer_row, None, readings.dims)
    per_frame = {
        "a": block_masses(legacy_weights, blocks),
        "b": block_masses(readings.rows.weights(layer), blocks),
        "e": block_masses(readings.reference.eager[layer], blocks),
    }
    masses = {name: group_masses(weights.double().cpu().numpy(), is_evidence) for name, weights in per_frame.items()}
    channels = readings.reference.kernel[layer].double().cpu().numpy()                 # [heads, 1 + frames]
    masses["k"] = group_masses(channels[:, 1:], is_evidence, other=channels[:, OTHER_CHANNEL])
    return masses


def measure_item(item: PhotoItem, readings: Readings, writer: Any) -> str:
    """One forward of the item's plain prompt and its reference.csv lines. Returns "" or why the row was skipped."""
    enc = encode_item(item, readings.backbone, readings.runtime.processor, PLAIN_LAYOUT, readings.runtime.device)
    ids = enc["input_ids"][0].cpu()
    if int(ids.shape[0]) > readings.max_seq_tokens:
        return "too_long"
    try:
        blocks, _ = bb.blocks(readings.backbone, ids, readings.special_ids, PLAIN_LAYOUT)
    except ValueError:
        return "layout_skip"
    if len(blocks) != len(item.frames):
        return "layout_skip"
    readings.legacy.clear()
    readings.rows.clear()
    readings.reference.start_row(blocks)
    dense_forward(readings.reader, enc)
    is_evidence = np.array([frame in item.evidence for frame in range(len(blocks))])
    with torch.inference_mode():
        for layer in readings.capture_layers:
            masses = layer_readings(readings, layer, int(ids.shape[0]) - 1, blocks, is_evidence)
            for head in range(masses["a"].shape[0]):
                for group_index, group in enumerate(GROUPS):
                    values = [f"{masses[name][head, group_index]:.7f}" for name in ("a", "b", "e", "k")]
                    writer.writerow([item.qid, item.qtype, layer, head, group] + values)
    return ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(parser.add_argument_group("data"), frame_set=False)
    add_model_args(parser.add_argument_group("backbone"))
    add_row_args(parser.add_argument_group("rows"), limit=20, limit_help="rows per task")
    check = parser.add_argument_group("check")
    check.add_argument("--layers", nargs="+", type=int, default=list(DEFAULT_LAYERS), help="decoder module indices")
    check.add_argument("--max-seq-tokens", type=int, default=60000, help="longer prompts are skipped")
    check.add_argument("--output", type=Path, required=True, help="output root; the run dir is created under it")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.k_list = None               # video_items' strata knob: the check takes --limit rows per task, as the A/B did
    backbone = resolve_backbone(args)
    if backbone.family != "qwen2.5-vl":
        raise SystemExit(f"the legacy reading exists for Qwen2.5-VL only; got --backbone {backbone.name}")
    data = resolve_data(args)
    if data.spec.name == "mmred":
        raise SystemExit("the check reads video rows (the A/B's cell); MMReD rows are not wired here")
    args.qtypes = args.qtypes or list(data.spec.qtypes)
    run_dir = new_run_dir(args.output, job_tag())
    write_config(run_dir, {**vars(args), "arm": "plain", "rows": data.split_name, "backbone": backbone.name,
                           "model_id": backbone.model_id})
    runtime = load_model(backbone, max_pixels=args.max_pixels)
    decoder_layers = get_layers(runtime.model)
    reader = make_reader(runtime, data.spec, hooks=True)
    legacy = QKCapture(decoder_layers, args.layers).install()
    totals: Dict[str, int] = defaultdict(int)
    started = time.time()
    with open(run_dir / "reference.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        with KernelReference(decoder_layers, args.layers) as reference, \
                AttentionRows(decoder_layers, args.layers, backbone=backbone.name) as rows:
            readings = Readings(runtime, reader, backbone, bb.special_ids(backbone, runtime.tokenizer),
                                decoder_layers, attention_dims(runtime.model), list(args.layers), legacy, rows,
                                reference, args.max_seq_tokens)
            for item in video_items(args, data, runtime.tokenizer, totals):
                totals[measure_item(item, readings, writer) or "rows"] += 1
                handle.flush()
                if totals["rows"] % 10 == 0:
                    print(f"  {item.qtype}: {totals['rows']} rows ({time.time() - started:.0f}s)", flush=True)
    legacy.remove()
    reader.hooks.remove()
    skips = {name: count for name, count in totals.items() if name in ("too_long", "layout_skip")}
    print(f"=== ATTENTION REFERENCE {data.spec.name}/{data.split_name} layers={args.layers} rows={totals['rows']} "
          f"skips={skips} captured calls with a mask={reference.masked_calls} ===")
    print("wrote", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
