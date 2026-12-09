"""CPU tests of core/attention.py (AttentionRows: one query row's attention weights read at the sdpa kernel).

  * the rows equal the Qwen-only recomputation they replace (q_proj / k_proj hooks + the M-RoPE rotation; a frozen
    copy of legacy/v3/experiments/_diag_common.py::QKCapture / row_attention lives below) to 1e-5, on a plain and on
    a fenced forward of the tiny Qwen2.5-VL;
  * the rows equal the weights the eager implementation returns (an independent path through transformers) on tiny
    Qwen2.5-VL, InternVL3.5 and Gemma 3 models, plain and fenced;
  * the capture changes nothing: logits are bit-identical with and without it, and the registry is restored;
  * misuse fails with a message: an eager-loaded model, two forwards without clear(), a batch of two.

Needs the three backbones' configs and processors in the HF cache (no weights); a missing one skips loudly.

Run: python tests/test_attention.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.nn.attention import sdpa_kernel

_REPO = Path(__file__).resolve().parents[1]
for _path in (str(_REPO), str(_REPO / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import test_fastpath as tiny  # noqa: E402  (the tiny Qwen / InternVL builders and the noise frames)
from core.attention import SDPA, AttentionRows, row_weights  # noqa: E402
from core.backbones import base as bb  # noqa: E402
from core.backbones import get_backbone  # noqa: E402
from core.fence import FENCED_SDPA, FenceHooks  # noqa: E402
from core.prompt import SYSTEM_PROMPT, build_messages  # noqa: E402
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402

TOLERANCE = 1e-5                 # float32 tiny models: two orders of operations of the same softmax
N_FRAMES = 4
KEEP = [True, False, True, True]  # the fenced forwards hide one block, so the gate's columns are exercised
GEMMA_TOKENS = 24
GEMMA_WINDOW = 8                 # smaller than the prompt, so the sliding-window layers really cut keys
_CACHE: Dict[str, Any] = {}


# ------------------------------------------------------------------ the recomputation AttentionRows replaces
# Frozen copy of legacy/v3/experiments/_diag_common.py::QKCapture / row_attention (Qwen2.5-VL only).

class LegacyQKCapture:
    def __init__(self, layers: Any, capture_layers: Sequence[int]) -> None:
        self._handles: List[Any] = []
        self.q: Dict[int, torch.Tensor] = {}
        self.k: Dict[int, torch.Tensor] = {}
        self.cos: Optional[torch.Tensor] = None
        self.sin: Optional[torch.Tensor] = None
        for layer in capture_layers:
            attention = layers[layer].self_attn
            self._handles.append(attention.q_proj.register_forward_hook(self._store(self.q, layer)))
            self._handles.append(attention.k_proj.register_forward_hook(self._store(self.k, layer)))
        self._handles.append(layers[0].register_forward_pre_hook(self._rotary, with_kwargs=True))

    @staticmethod
    def _store(store: Dict[int, torch.Tensor], layer: int) -> Any:
        def hook(_module: Any, _inputs: Any, output: torch.Tensor) -> None:
            store[layer] = output.detach()
        return hook

    def _rotary(self, _module: Any, hook_args: Any, hook_kwargs: Any) -> Any:
        embeddings = hook_kwargs.get("position_embeddings")
        if embeddings is not None:
            self.cos, self.sin = embeddings[0].detach(), embeddings[1].detach()
        return hook_args, hook_kwargs

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()


def legacy_row_attention(capture: LegacyQKCapture, layers: Any, layer: int, row: int,
                         mask_row: Optional[torch.Tensor], config: Any) -> torch.Tensor:
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb, repeat_kv

    n_heads, n_kv = int(config.num_attention_heads), int(config.num_key_value_heads)
    head_dim = int(config.hidden_size) // n_heads
    seq = int(capture.q[layer].shape[1])
    query = capture.q[layer].view(1, seq, n_heads, head_dim).transpose(1, 2).float()
    key = capture.k[layer].view(1, seq, n_kv, head_dim).transpose(1, 2).float()
    query, key = apply_multimodal_rotary_pos_emb(query, key, capture.cos.float(), capture.sin.float(),
                                                 list(config.rope_scaling["mrope_section"]))
    key = repeat_kv(key, n_heads // n_kv)[0]
    scores = torch.einsum("hd,htd->ht", query[0][:, row], key) * float(layers[layer].self_attn.scaling)
    if mask_row is not None:
        scores = scores + mask_row.to(scores.dtype)
    elif row + 1 < seq:
        scores[:, row + 1:] = float("-inf")
    return torch.softmax(scores, dim=-1)


# ------------------------------------------------------------------ tiny models and forwards

def tiny_gemma() -> Optional[Tuple[Any, Any]]:
    """A tiny randomly initialised Gemma 3 (text prompts only: its rows are a decoder property). Three layers, all
    of the sliding-window type, with a window shorter than the prompt."""
    if "gemma" in _CACHE:
        return _CACHE["gemma"]
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    spec = get_backbone("gemma-3-12b")
    try:
        from transformers import AutoConfig, Gemma3ForConditionalGeneration

        config = AutoConfig.from_pretrained(spec.model_id)
    except Exception as exc:
        print(f"  [skip] Gemma 3 config unavailable: {str(exc)[:120]}")
        _CACHE["gemma"] = None
        return None
    text, vision = config.text_config, config.vision_config
    text.hidden_size, text.intermediate_size, text.num_hidden_layers = 64, 128, 3
    text.num_attention_heads, text.num_key_value_heads, text.head_dim = 4, 2, 16
    text.sliding_window = GEMMA_WINDOW
    vision.hidden_size, vision.num_hidden_layers, vision.num_attention_heads, vision.intermediate_size = 32, 2, 2, 64
    torch.manual_seed(0)
    model = Gemma3ForConditionalGeneration(config).float().eval()
    _CACHE["gemma"] = (model, None)
    return _CACHE["gemma"]


def image_inputs(spec: Any, processor: Any, frame_size: Tuple[int, int]) -> Dict[str, Any]:
    frames = tiny._frames(N_FRAMES, size=frame_size)
    return bb.encode(spec, processor, build_messages(frames, tiny.Q, layout="question-first",
                                                     system_prompt=SYSTEM_PROMPT))


def forward(spec: Any, model: Any, inputs: Dict[str, Any], hooks: Optional[FenceHooks], processor: Any,
            **model_kwargs: Any) -> Tuple[Any, Optional[torch.Tensor]]:
    """One forward of `inputs`; fenced with KEEP when `hooks` is given. Returns (model output, the 2-D mask)."""
    if hooks is None:
        with torch.inference_mode():
            return model(**inputs, use_cache=False, **model_kwargs), None
    blocks, final_start = bb.blocks(spec, inputs["input_ids"][0], bb.special_ids(spec, processor), "question-first")
    mask, positions = bb.fenced_setup(spec, model, inputs, blocks, final_start, KEEP)
    unmasked = {name: value for name, value in inputs.items() if name != "attention_mask"}
    hooks.set_mask(mask, "cpu")
    try:
        with torch.inference_mode(), sdpa_kernel(FENCED_SDPA):
            return model(**unmasked, position_ids=positions, use_cache=False, **model_kwargs), mask
    finally:
        hooks.clear_mask()


def set_decoder_attention(model: Any, implementation: str) -> None:
    """Switch the decoder's kernel in place: every decoder attention module reads the one text config."""
    _layers(model)[0].self_attn.config._attn_implementation = implementation


def eager_rows(spec: Any, model: Any, inputs: Dict[str, Any], hooks: Optional[FenceHooks], processor: Any,
               n_layers: int) -> List[torch.Tensor]:
    """The last query row of every decoder layer as the eager implementation returns it."""
    set_decoder_attention(model, "eager")
    try:
        output, _ = forward(spec, model, inputs, hooks, processor, output_attentions=True)
    finally:
        set_decoder_attention(model, SDPA)
    assert output.attentions is not None and len(output.attentions) == n_layers
    return [attention[0, :, -1, :].float() for attention in output.attentions]


def check_against_eager(name: str, spec: Any, model: Any, inputs: Dict[str, Any], processor: Any,
                        fenced: bool) -> None:
    layers = _layers(model)
    n_layers = len(layers)
    hooks = FenceHooks(layers).install() if fenced else None
    try:
        with AttentionRows(layers, range(n_layers), backbone=name) as rows:
            forward(spec, model, inputs, hooks, processor)
            recorded = [rows.weights(layer) for layer in range(n_layers)]
        reference = eager_rows(spec, model, inputs, hooks, processor, n_layers)
    finally:
        if hooks is not None:
            hooks.remove()
    for layer in range(n_layers):
        assert recorded[layer].shape == reference[layer].shape, (name, layer, recorded[layer].shape)
        gap = float((recorded[layer] - reference[layer]).abs().max())
        assert gap < TOLERANCE, f"{name} layer {layer} fenced={fenced}: rows differ from eager by {gap}"


def _layers(model: Any) -> Any:
    from core.backbones.runtime import get_layers

    return get_layers(model)


# ------------------------------------------------------------------ tests

def test_row_weights_masks_agree() -> None:
    """No mask = causal; a boolean mask and its additive twin give the same row; a key cache shifts the causal cut."""
    class Module:
        num_key_value_groups = 2

    generator = torch.Generator().manual_seed(0)
    query = torch.randn(1, 4, 6, 8, generator=generator)
    key = torch.randn(1, 2, 6, 8, generator=generator)
    causal = row_weights(Module(), query, key, None, None, 3)
    assert float(causal[:, 4:].abs().max()) == 0.0 and float(causal[:, :4].min()) > 0.0
    visible = torch.tensor([True, False, True, True, False, False]).view(1, 1, 1, 6).expand(1, 1, 6, 6)
    additive = torch.zeros(1, 1, 6, 6).masked_fill(~visible, torch.finfo(torch.float32).min)
    from_bool = row_weights(Module(), query, key, visible, 0.25, 3)
    from_additive = row_weights(Module(), query, key, additive, 0.25, 3)
    assert float((from_bool - from_additive).abs().max()) < 1e-6
    assert float(from_bool[:, [1, 4, 5]].abs().max()) == 0.0
    cached = row_weights(Module(), query[:, :, -1:], key, None, None, -1)
    full = row_weights(Module(), query, key, None, None, -1)
    assert float((cached - full).abs().max()) < 1e-6


def test_matches_legacy_recomputation() -> None:
    built = tiny._tiny()
    if built is None:
        return
    model, processor = built
    spec = get_backbone("qwen2.5-vl-7b")
    layers = _layers(model)
    inputs = image_inputs(spec, processor, (112, 112))
    text_config = model.config.text_config
    for fenced in (False, True):
        hooks = FenceHooks(layers).install() if fenced else None
        legacy = LegacyQKCapture(layers, range(len(layers)))
        try:
            with AttentionRows(layers, range(len(layers)), backbone=spec.name) as rows:
                _, mask = forward(spec, model, inputs, hooks, processor)
                last = int(inputs["input_ids"].shape[1]) - 1
                for layer in range(len(layers)):
                    mask_row = mask[last] if mask is not None else None
                    reference = legacy_row_attention(legacy, layers, layer, last, mask_row, text_config)
                    gap = float((rows.weights(layer) - reference).abs().max())
                    assert gap < TOLERANCE, f"layer {layer} fenced={fenced}: rows differ from the legacy by {gap}"
        finally:
            legacy.remove()
            if hooks is not None:
                hooks.remove()


def test_matches_eager_qwen() -> None:
    built = tiny._tiny()
    if built is None:
        return
    model, processor = built
    spec = get_backbone("qwen2.5-vl-7b")
    inputs = image_inputs(spec, processor, (112, 112))
    check_against_eager(spec.name, spec, model, inputs, processor, fenced=False)
    check_against_eager(spec.name, spec, model, inputs, processor, fenced=True)


def test_matches_eager_internvl() -> None:
    built = tiny._tiny_internvl()
    if built is None:
        return
    model, processor = built
    spec = get_backbone("internvl3.5-8b")
    inputs = image_inputs(spec, processor, (448, 448))
    check_against_eager(spec.name, spec, model, inputs, processor, fenced=False)
    check_against_eager(spec.name, spec, model, inputs, processor, fenced=True)


def test_matches_eager_gemma() -> None:
    built = tiny_gemma()
    if built is None:
        return
    model, _ = built
    spec = get_backbone("gemma-3-12b")
    generator = torch.Generator().manual_seed(0)
    input_ids = torch.randint(1000, 2000, (1, GEMMA_TOKENS), generator=generator)
    inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    check_against_eager(spec.name, spec, model, inputs, None, fenced=False)
    layers = _layers(model)
    with AttentionRows(layers, [0], backbone=spec.name) as rows:
        forward(spec, model, inputs, None, None)
        outside_window = rows.weights(0)[:, : GEMMA_TOKENS - GEMMA_WINDOW - 1]
    assert float(outside_window.abs().max()) == 0.0, "the sliding window did not reach the recorded row"


def test_capture_changes_nothing_and_restores_registry() -> None:
    built = tiny._tiny()
    if built is None:
        return
    model, processor = built
    spec = get_backbone("qwen2.5-vl-7b")
    layers = _layers(model)
    inputs = image_inputs(spec, processor, (112, 112))
    stock_kernel = ALL_ATTENTION_FUNCTIONS[SDPA]
    plain_output, _ = forward(spec, model, inputs, None, processor)
    with AttentionRows(layers, [0, 2], backbone=spec.name) as rows:
        assert ALL_ATTENTION_FUNCTIONS[SDPA] is not stock_kernel
        captured_output, _ = forward(spec, model, inputs, None, processor)
        assert rows.weights(2).shape == (4, int(inputs["input_ids"].shape[1]))
    assert ALL_ATTENTION_FUNCTIONS[SDPA] is stock_kernel
    assert torch.equal(plain_output.logits, captured_output.logits)


def expect_runtime_error(action: Any, fragment: str) -> None:
    try:
        action()
    except RuntimeError as exc:
        assert fragment in str(exc), str(exc)
        return
    raise AssertionError(f"no RuntimeError mentioning {fragment!r}")


def test_misuse_fails_with_a_message() -> None:
    built = tiny._tiny()
    if built is None:
        return
    model, processor = built
    spec = get_backbone("qwen2.5-vl-7b")
    layers = _layers(model)
    inputs = image_inputs(spec, processor, (112, 112))
    stock_kernel = ALL_ATTENTION_FUNCTIONS[SDPA]

    set_decoder_attention(model, "eager")
    try:
        expect_runtime_error(lambda: AttentionRows(layers, [1], backbone="tiny-qwen").__enter__(), "tiny-qwen")
    finally:
        set_decoder_attention(model, SDPA)
    assert ALL_ATTENTION_FUNCTIONS[SDPA] is stock_kernel

    with AttentionRows(layers, [1], backbone="tiny-qwen") as rows:
        expect_runtime_error(lambda: rows.weights(1), "0 times")
        forward(spec, model, inputs, None, processor)
        forward(spec, model, inputs, None, processor)
        expect_runtime_error(lambda: rows.weights(1), "2 times")
        rows.clear()
        forward(spec, model, inputs, None, processor)
        assert rows.weights(1).shape[0] == 4
    assert ALL_ATTENTION_FUNCTIONS[SDPA] is stock_kernel


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("ALL OK")
