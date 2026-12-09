"""TEMPORARY shim (restructure step R5; deleted at R10 / R11 with its last callers).

The backbone-agnostic handles (ModelRuntime, get_layers, text_config, get_rope_index_fn, move_to_device) moved to
core.backbones.runtime and are re-exported here. What still lives here is the Qwen-named API of the scripts that
address the model by name instead of by spec: load_runtime (experiments/probe_hahn.py) and the three-key
special_ids (tests/test_model.py, tests/test_backbones.py). Frozen original: legacy/v3/core/model.py.

Contract (tests/test_model.py — CPU parts only; loading needs a GPU):
  * load_runtime() defaults to MODEL_ID, 4-bit nf4 + double quant, bf16 compute, sdpa.
    "eager" is refused (masks + speed). The model is put in eval() and never trained.
  * special_ids() returns the ids of VISION_START / VISION_END / IMAGE_PAD.
"""
from __future__ import annotations

from typing import Any, Dict

from .backbones.runtime import ModelRuntime, get_layers, get_rope_index_fn, move_to_device, text_config
from .constants import MODEL_ID

__all__ = ["ModelRuntime", "get_layers", "get_rope_index_fn", "load_runtime", "move_to_device", "special_ids",
           "text_config"]


def load_runtime(model_name: str = MODEL_ID, *, attn_implementation: str = "sdpa",
                 use_4bit: bool = True, device_map: Any = "cuda") -> ModelRuntime:
    """Frozen Qwen2.5-VL runtime — kept for the scripts that still address the model by name.
    Since the backbone seam this is core.backbones.base.load_runtime on the Qwen spec (a
    different `model_name` = the same spec with that HF id / path). Twin: runtime.py:47."""
    from dataclasses import replace

    from .backbones.base import load_runtime as _load_runtime
    from .backbones.qwen2_5_vl import QWEN2_5_VL_7B

    spec = QWEN2_5_VL_7B if str(model_name) == MODEL_ID else replace(QWEN2_5_VL_7B, model_id=str(model_name))
    return _load_runtime(spec, attn_implementation=attn_implementation, use_4bit=use_4bit, device_map=device_map)


def special_ids(processor: Any) -> Dict[str, int]:
    """{'vision_start': id, 'vision_end': id, 'image_pad': id} via the tokenizer — the Qwen
    spec's ids in the legacy three-key shape (core.backbones.base.special_ids also carries
    turn_end). Pinned by tests/test_model.py::test_special_ids (CPU: tokenizer only)."""
    from .backbones.base import special_ids as _special_ids
    from .backbones.qwen2_5_vl import QWEN2_5_VL_7B

    return _special_ids(QWEN2_5_VL_7B, processor).legacy()
