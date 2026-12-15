"""One query row's attention weights at chosen decoder layers, on any backbone whose decoder runs the sdpa kernel.

The sdpa kernel never returns weights. Every backbone of the registry (Qwen2.5-VL, InternVL3.5 = Qwen3 text model,
Gemma 3) calls its kernel through transformers' attention registry:

    ALL_ATTENTION_FUNCTIONS["sdpa"](module, query, key, value, attention_mask, scaling=module.scaling, ...)

with query / key already rotary-embedded ([batch, heads, positions, head_dim] / [batch, kv_heads, keys, head_dim]).
AttentionRows wraps that one entry while it is active: for the chosen decoder layers it recomputes the softmax of one
query row from the very tensors the kernel receives (scores = q . k * scaling + mask), then hands the call to the
stock kernel unchanged, so the forward itself is bit-identical with and without the capture.

Replaces experiments/_diag_common.py::QKCapture + row_attention (Qwen-only: they hooked q_proj / k_proj and re-applied
the M-RoPE rotation; frozen in legacy/v3). tests/test_attention.py pins the rows against that recomputation and
against the eager implementation's returned weights on tiny Qwen / InternVL / Gemma models.
"""
from __future__ import annotations

import sys
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
from transformers.integrations.sdpa_attention import repeat_kv
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

SDPA = "sdpa"                   # the registry key every backbone of core/backbones is loaded with
ROW_SUM_TOLERANCE = 1e-3        # a softmax row must sum to one within this (float32 over up to ~60k keys)


def row_weights(module: Any, query: torch.Tensor, key: torch.Tensor, attention_mask: Optional[torch.Tensor],
                scaling: Optional[float], row: int, is_causal: Optional[bool] = None) -> torch.Tensor:
    """[heads, keys] float32 softmax weights of query position `row`, from the kernel's own arguments.

    Mirrors transformers.integrations.sdpa_attention.sdpa_attention_forward: keys are repeated per KV group, an
    additive mask is added, a boolean mask hides its False entries, and no mask means causal attention (with a key
    cache the queries are the last positions of the keys)."""
    keys = repeat_kv(key, int(getattr(module, "num_key_value_groups", 1)))[0].float()        # [heads, keys, dim]
    n_queries, n_keys = int(query.shape[2]), int(keys.shape[1])
    row_index = row % n_queries
    scale = float(scaling) if scaling is not None else float(query.shape[-1]) ** -0.5
    scores = torch.einsum("hd,htd->ht", query[0, :, row_index].float(), keys) * scale
    if attention_mask is None:
        causal = is_causal if is_causal is not None else (n_queries > 1 and getattr(module, "is_causal", True))
        last_visible = n_keys - n_queries + row_index
        if causal and last_visible + 1 < n_keys:
            scores[:, last_visible + 1:] = float("-inf")
    elif attention_mask.dtype == torch.bool:
        scores = scores.masked_fill(~attention_mask[0, :, row_index, :n_keys], float("-inf"))
    else:
        scores = scores + attention_mask[0, :, row_index, :n_keys].float()
    weights = torch.softmax(scores, dim=-1)
    row_sum = float(weights.sum(-1).mean())
    assert abs(row_sum - 1.0) < ROW_SUM_TOLERANCE, f"softmax rows sum to {row_sum}"
    return weights


class AttentionRows:
    """Context manager: while active, every forward records the attention weights of query position `row` at the
    decoder modules `capture_layers` (0-based indices into `layers`, as FenceHooks numbers them).

        with AttentionRows(bb_layers, [19, 23], backbone=spec.name) as rows:
            model(**inputs)                       # one forward, batch of one
            weights = rows.weights(19)            # [heads, keys] float32, on the model's device
            rows.clear()                          # before the next forward

    A PEFT wrap needs no care: the kernel's arguments already carry the LoRA'd projections.
    `weights(L)` raises unless layer L ran its attention exactly once since the last clear(): zero means the backbone
    does not reach the sdpa registry entry, more than one means a decode loop ran inside the capture."""

    def __init__(self, layers: Any, capture_layers: Sequence[int], *, row: int = -1, backbone: str = "") -> None:
        self._layers = layers
        self._capture = [int(layer) for layer in capture_layers]
        self._row = row
        self._backbone = backbone or "this backbone"
        self._layer_of_module: Dict[int, int] = {}
        self._weights: Dict[int, torch.Tensor] = {}
        self._calls: Dict[int, int] = {}
        self._stock_kernel: Optional[Callable[..., Any]] = None
        self._had_local_override = False

    def _check_module(self, layer: int, module: Any) -> None:
        """Fail before the forward, naming the backbone, when a layer cannot be recorded faithfully."""
        implementation = getattr(getattr(module, "config", None), "_attn_implementation", None)
        if implementation != SDPA:
            raise RuntimeError(f"{self._backbone}: decoder layer {layer} runs attn_implementation={implementation!r}; "
                               f"AttentionRows records the {SDPA!r} kernel only")
        registry = getattr(sys.modules.get(type(module).__module__), "ALL_ATTENTION_FUNCTIONS", None)
        if registry is not ALL_ATTENTION_FUNCTIONS:
            raise RuntimeError(f"{self._backbone}: {type(module).__module__} does not dispatch through transformers' "
                               "global attention registry; its rows cannot be recorded")
        if getattr(module, "attn_logit_softcapping", None) is not None:
            raise RuntimeError(f"{self._backbone}: decoder layer {layer} soft-caps its attention logits, which the "
                               "sdpa kernel ignores; the recorded rows would not be the model's")

    def __enter__(self) -> "AttentionRows":
        for layer in self._capture:
            module = self._layers[layer].self_attn
            self._check_module(layer, module)
            self._layer_of_module[id(module)] = layer
        stock_kernel = ALL_ATTENTION_FUNCTIONS[SDPA]
        self._stock_kernel = stock_kernel
        self._had_local_override = stock_kernel is not type(ALL_ATTENTION_FUNCTIONS)._global_mapping[SDPA]

        def recording_kernel(module: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                             attention_mask: Optional[torch.Tensor] = None, **kwargs: Any) -> Any:
            layer = self._layer_of_module.get(id(module))
            if layer is not None:
                if int(query.shape[0]) != 1:
                    raise RuntimeError(f"AttentionRows records a batch of one; got {int(query.shape[0])} rows")
                self._weights[layer] = row_weights(module, query, key, attention_mask, kwargs.get("scaling"),
                                                   self._row, kwargs.get("is_causal")).detach()
                self._calls[layer] = self._calls.get(layer, 0) + 1
            return stock_kernel(module, query, key, value, attention_mask, **kwargs)

        ALL_ATTENTION_FUNCTIONS[SDPA] = recording_kernel
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self._had_local_override:
            ALL_ATTENTION_FUNCTIONS[SDPA] = self._stock_kernel
        else:
            del ALL_ATTENTION_FUNCTIONS[SDPA]
        self._layer_of_module.clear()

    def clear(self) -> None:
        """Forget the rows of the last forward (call between forwards)."""
        self._weights.clear()
        self._calls.clear()

    def weights(self, layer: int) -> torch.Tensor:
        """[heads, keys] weights of decoder module `layer` from the one forward since the last clear()."""
        calls = self._calls.get(layer, 0)
        if calls != 1:
            raise RuntimeError(f"{self._backbone}: decoder layer {layer} ran its sdpa attention {calls} times since "
                               "the last clear() (expected exactly one forward inside the capture)")
        return self._weights[layer]

    def layers(self) -> List[int]:
        return list(self._capture)
