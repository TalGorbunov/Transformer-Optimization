"""Greedy decoding restricted to a dataset's answer form (evaluate.py --readout constrained).

Why: the official MMReD inference does not rely on the system prompt to get a bare answer. For every non-thinking
model, data/mmred_hf/upstream_repo/scripts/openai_server_inference.py passes the server a JSON schema per answer type
(guided_json: {answer: one of the six rooms} | {answer: int} | {answer: one of the people or "Nobody"}) at
temperature 0. A model that would reason aloud first cannot do so under that schema. Qwen2.5-VL-32B does reason
aloud under free generation: on 324 of 480 seq_len_8 rows it was cut at the token budget before any answer
(outputs/mechanism/b3/mmred, 2026-12-09), while the 7B follows the prompt's format unaided.

This module is that constraint for model.generate. The assistant turn is opened with the dataset's answer_prefix
('{ "answer": "' on MMReD); every next token must keep the generated text the beginning of an allowed answer (the
sample's AnswerForm: a choice or an integer, then the closing '" }'); once nothing can follow, only the end-of-turn
token is allowed. The test is on text, not on token ids, so tokens that merge characters ("B" + "athroom", '"' +
" }") need no list of their own.

Inside the schema's language two things are fixed that the server leaves to the model: the whitespace is the system
prompt's own form ({ "answer": <value> }), and a number is quoted as in the prompt's example ("3").
Pinned by tests/test_constrained.py and the mmred_plain_constrained run-dir golden.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch

from .data.base import AnswerForm


class ConstrainedDecoder:
    """One tokenizer's view of the answer forms: which tokens may follow a text. Tables are built on first use and
    kept (a form has a handful of reachable texts)."""

    def __init__(self, tokenizer: Any) -> None:
        single_tokens = [[token] for token in range(len(tokenizer))]
        self._texts: List[str] = tokenizer.batch_decode(single_tokens, skip_special_tokens=False,
                                                        clean_up_tokenization_spaces=False)
        self._pools: Dict[AnswerForm, List[int]] = {}
        self._steps: Dict[Tuple[AnswerForm, str], List[int]] = {}

    def text_of(self, tokens: Iterable[int]) -> str:
        """The text of a token sequence as the constraint reads it: the tokens' own texts, joined."""
        return "".join(self._texts[token] for token in tokens)

    def _pool(self, form: AnswerForm) -> List[int]:
        """The tokens made of the form's characters only; every token a step can allow is one of them."""
        if form not in self._pools:
            alphabet = form.alphabet
            self._pools[form] = [token for token, text in enumerate(self._texts) if text and alphabet.issuperset(text)]
        return self._pools[form]

    def next_tokens(self, form: AnswerForm, text: str) -> List[int]:
        """The tokens that extend `text` to the beginning of an allowed answer (none when nothing can follow)."""
        key = (form, text)
        if key not in self._steps:
            self._steps[key] = [token for token in self._pool(form) if form.accepts(text + self._texts[token])]
        return self._steps[key]

    def allowed(self, form: AnswerForm, text: str, eos_id: int) -> List[int]:
        """What generation may emit after `text`: the extending tokens, and the end-of-turn token once the answer
        is complete (or when nothing extends it, so that a text outside the form ends instead of running on)."""
        extending = self.next_tokens(form, text)
        if form.complete(text) or not extending:
            return extending + [eos_id]
        return extending

    def generate(self, model: Any, enc: Dict[str, Any], prefix_ids: Sequence[int], form: AnswerForm, *,
                 eos_id: int, max_new: int) -> str:
        """Greedy generation after prompt + forced prefix under `form`. Returns the text after the prefix."""
        prompt_ids = enc["input_ids"]
        prefix = torch.tensor([list(prefix_ids)], dtype=prompt_ids.dtype, device=prompt_ids.device)
        input_ids = torch.cat([prompt_ids, prefix], dim=1)
        inputs = {**enc, "input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
        n_forced = int(input_ids.shape[1])

        def allowed_tokens(_batch: int, sequence: torch.Tensor) -> List[int]:
            return self.allowed(form, self.text_of(sequence[n_forced:].tolist()), eos_id)

        generated = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, pad_token_id=eos_id,
                                   eos_token_id=eos_id, prefix_allowed_tokens_fn=allowed_tokens)
        return self.text_of(token for token in generated[0, n_forced:].tolist() if token != eos_id)
