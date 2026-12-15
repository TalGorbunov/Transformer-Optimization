"""The loaded backbone and the handles every script needs into it, for any registered spec.

Moved verbatim from core/model.py (2026-12, restructure step R5) so that core.backbones.base no longer imports
core.model while core.model imports it back. Layering: core.fence < core.backbones.runtime < core.backbones.base.
Frozen original: legacy/v3/core/model.py. Twin of the bodies: legacy/v1/gnnformer/runtime.py.

Contract (tests/test_model.py, tests/test_backbones.py — CPU parts only; loading needs a GPU):
  * get_layers() returns the language-model decoder layer list across HF layout variants.
  * get_rope_index_fn() finds the M-RoPE position builder through the HF nesting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import torch


@dataclass(frozen=True)
class ModelRuntime:
    model_name: str
    processor: Any
    model: Any
    spec: Any = None            # the core.backbones.BackboneSpec this runtime was loaded from

    @property
    def tokenizer(self) -> Any:
        return self.processor.tokenizer

    @property
    def device(self) -> torch.device:
        return self.model.device


def get_layers(model: Any) -> Any:
    """The LM decoder layer list (model.model.language_model.layers on this HF version).
    Twin: runtime.py:70 (verbatim)."""
    for getter in (
        lambda m: getattr(getattr(getattr(m, "model", None), "language_model", None), "layers", None),
        lambda m: getattr(getattr(m, "language_model", None), "layers", None),
        lambda m: getattr(getattr(m, "model", None), "layers", None),
    ):
        layers = getter(model)
        if layers is not None and len(layers) > 0:
            return layers
    raise RuntimeError("couldn't find transformer decoder layers on this model")


def text_config(model: Any) -> Any:
    """The text sub-config (hidden_size, num_hidden_layers, rope_scaling...). Twin: runtime.py:83."""
    return model.config.text_config if hasattr(model.config, "text_config") else model.config


def get_rope_index_fn(model: Any) -> Any:
    """The model's multimodal RoPE position builder (its location differs across HF versions
    and wrappers): walks PEFT's get_base_model() and the `.model` nesting (ForConditionalGeneration
    -> inner model) until an object owns get_rope_index. Twin: runtime.py:110 (two levels only —
    the 2026-09-23 C2 failure: a PeftModel resolves `.model` to the OUTER model, one level short)."""
    obj = model
    for _ in range(6):
        fn = getattr(obj, "get_rope_index", None)
        if callable(fn):
            return fn
        base = getattr(obj, "get_base_model", None)       # PeftModel -> the wrapped model
        nxt = base() if callable(base) else None
        if nxt is None or nxt is obj:
            nxt = getattr(obj, "model", None)              # ForConditionalGeneration -> inner model
        if nxt is None or nxt is obj:
            break
        obj = nxt
    raise RuntimeError("get_rope_index not found on this model")


def move_to_device(inputs: Dict[str, Any], device: Any) -> Dict[str, Any]:
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
