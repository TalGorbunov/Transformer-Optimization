#!/usr/bin/env python3
"""CPU tests of the constrained readout (core/constrained.py, core.data.base.AnswerForm, MMReD's three forms,
evaluate.py --readout constrained):

  * AnswerForm: which texts begin an allowed answer and which are complete, for a choice form and an integer form.
  * MMReD: a row's form is keyed by its `atype` (the official inference's schema key); every fixture row's gold,
    written in the paper's output format, is a complete answer of its own form.
  * ConstrainedDecoder on a stub tokenizer: a step allows exactly the tokens that keep the text an allowed
    beginning (merged tokens included), the end-of-turn token only once the answer is complete, and a greedy walk
    that always prefers a forbidden token still ends in an allowed answer.
  * on the real Qwen2.5-VL tokenizer: the tokens of every allowed answer are accepted step by step, and seeded
    random walks through the allowed tokens always end complete.
  * on the tiny random model: one_pass under readout="constrained" returns prefix + a complete answer that the
    dataset's parser reads as a member of the form; the fenced decoders refuse the readout.

Run: python tests/test_constrained.py   (the last two skip when the Qwen2.5-VL config / processor are not cached)
"""
from __future__ import annotations

import random
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional, Sequence

_REPO = Path(__file__).resolve().parents[1]
for _path in (str(_REPO), str(_REPO / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import _golden  # noqa: E402
import test_method as method_fixture  # noqa: E402
from core.constants import CHARS, NOBODY, ROOMS  # noqa: E402
from core.constrained import ConstrainedDecoder  # noqa: E402
from core.data import AnswerForm, get_dataset  # noqa: E402
from core.data.mmred import ANSWER_FORMS, MAX_ANSWER_DIGITS  # noqa: E402
from core.method import READOUTS, make_reader, one_pass  # noqa: E402
from core.prompt import ANSWER_CLOSING, ANSWER_PREFIX, ARMS, answer_target  # noqa: E402

EOS = 0
STUB_TEXTS = ["<eos>", "K", "itchen", "Kitchen", "Kit", "chen", "Garden", "G", "arden", '"', " }", '" }', "Office",
              "Off", "x", "Kitchens", "1", "2", "12", "0", "", "ice"]
ROOM_FORM = AnswerForm(choices=("Kitchen", "Garden", "Office"), closing='" }')
NUMBER_FORM = AnswerForm(max_digits=2, closing='" }')
RANDOM_WALKS = 200
MAX_WALK_STEPS = 16                  # the longest answer spelled one character per token: Bathroom" } = 11
MAX_NEW = 16                         # so a random model that spells letter by letter still finishes


class StubTokenizer:
    """len() tokens whose texts are STUB_TEXTS; batch_decode of single-token sequences, as ConstrainedDecoder asks."""

    def __len__(self) -> int:
        return len(STUB_TEXTS)

    def batch_decode(self, sequences: Sequence[Sequence[int]], **_kwargs: Any) -> List[str]:
        return ["".join(STUB_TEXTS[token] for token in sequence) for sequence in sequences]


def raises_value_error(call: Any, *args: Any, **kwargs: Any) -> bool:
    try:
        call(*args, **kwargs)
    except ValueError:
        return True
    return False


def texts(tokens: Sequence[int]) -> List[str]:
    return sorted(STUB_TEXTS[token] for token in tokens)


def test_answer_form() -> None:
    for beginning in ("", "K", "Kitchen", 'Kitchen"', 'Kitchen" ', 'Kitchen" }', "Off"):
        assert ROOM_FORM.accepts(beginning), beginning
    for refused in ("k", "Kitchens", 'Kitchen" }x', "Bedroom", '"', " "):
        assert not ROOM_FORM.accepts(refused), refused
    assert ROOM_FORM.complete('Garden" }') and not ROOM_FORM.complete("Garden") and not ROOM_FORM.complete('Gar" }')
    for beginning in ("", "1", "12", '1"', '12" ', '07" }'):
        assert NUMBER_FORM.accepts(beginning), beginning
    for refused in ('"', "123", '123" }', "1a", '1" }"', " 1"):
        assert not NUMBER_FORM.accepts(refused), refused
    assert NUMBER_FORM.complete('3" }') and NUMBER_FORM.complete('12" }')
    assert not NUMBER_FORM.complete('" }') and not NUMBER_FORM.complete("12") and not NUMBER_FORM.complete('123" }')
    assert AnswerForm(choices=("A", "AB")).complete("A") and AnswerForm(choices=("A", "AB")).accepts("AB")
    assert raises_value_error(AnswerForm) and raises_value_error(AnswerForm, choices=("A",), max_digits=1)
    assert ROOM_FORM.alphabet == frozenset('KitchenGardenOffice" }')


def test_mmred_forms_follow_the_official_schemas() -> None:
    assert set(ANSWER_FORMS) == {"room", "number", "person"}
    assert ANSWER_FORMS["room"].choices == tuple(ROOMS) and ANSWER_FORMS["person"].choices == (*CHARS, NOBODY)
    assert ANSWER_FORMS["number"].max_digits == MAX_ANSWER_DIGITS and not ANSWER_FORMS["number"].choices
    assert all(form.closing == ANSWER_CLOSING for form in ANSWER_FORMS.values())
    spec = get_dataset("mmred")
    with tempfile.TemporaryDirectory() as tmp:
        samples = spec.load(_golden.write_mmred_root(Path(tmp) / "mmred"), _golden.MMRED_SPLIT)
    assert samples and {sample.meta["atype"] for sample in samples} == set(ANSWER_FORMS)
    for sample in samples:
        form = spec.answer_form(sample)
        assert form is ANSWER_FORMS[sample.meta["atype"]]
        gold_text = answer_target(sample.answer)
        assert gold_text.startswith(ANSWER_PREFIX) and form.complete(gold_text[len(ANSWER_PREFIX):]), sample.qid
    stray = SimpleNamespace(qid="q", meta={"atype": "letter"})
    assert raises_value_error(spec.answer_form, stray)
    assert get_dataset("vnbench").answer_form(samples[0]) is None, "a dataset without forms says so"


def test_decoder_steps_on_a_stub_vocabulary() -> None:
    decoder = ConstrainedDecoder(StubTokenizer())
    assert texts(decoder.next_tokens(ROOM_FORM, "")) == sorted(["K", "Kitchen", "Kit", "Garden", "G", "Office", "Off"])
    assert texts(decoder.next_tokens(ROOM_FORM, "Kit")) == ["chen"]
    assert texts(decoder.next_tokens(ROOM_FORM, "Off")) == ["ice"]
    assert texts(decoder.next_tokens(ROOM_FORM, "Kitchen")) == sorted(['"', '" }'])     # never "Kitchens"
    assert texts(decoder.next_tokens(ROOM_FORM, 'Kitchen"')) == [" }"]
    assert decoder.next_tokens(ROOM_FORM, 'Kitchen" }') == []
    assert decoder.allowed(ROOM_FORM, 'Kitchen" }', EOS) == [EOS], "a complete answer can only end"
    assert EOS not in decoder.allowed(ROOM_FORM, "Kitchen", EOS), "an unfinished answer cannot end"
    assert decoder.allowed(ROOM_FORM, "Bedroom", EOS) == [EOS], "a text outside the form ends instead of running on"
    assert texts(decoder.next_tokens(NUMBER_FORM, "")) == sorted(["1", "2", "12", "0"])
    assert texts(decoder.next_tokens(NUMBER_FORM, "1")) == sorted(["1", "2", "0", '"', '" }'])
    assert texts(decoder.next_tokens(NUMBER_FORM, "12")) == sorted(['"', '" }'])          # two digits at most
    assert decoder.text_of([3, 9, 10]) == 'Kitchen" }'


def test_a_walk_that_prefers_forbidden_tokens_still_ends_allowed() -> None:
    decoder = ConstrainedDecoder(StubTokenizer())
    preference = [STUB_TEXTS.index(text) for text in ("x", "Kitchens", "", "Kit", "12", "chen", '"', " }")]
    for form in (ROOM_FORM, NUMBER_FORM):
        tokens: List[int] = []
        for _step in range(MAX_WALK_STEPS):
            allowed = decoder.allowed(form, decoder.text_of(tokens), EOS)
            preferred = [token for token in preference if token in allowed]
            choice = preferred[0] if preferred else allowed[0]
            if choice == EOS:
                break
            tokens.append(choice)
        assert form.complete(decoder.text_of(tokens)), decoder.text_of(tokens)


def real_tokenizer() -> Optional[Any]:
    runtime = method_fixture.tiny_runtime()
    return None if runtime is None else runtime.tokenizer


def test_real_tokenizer_accepts_every_allowed_answer() -> None:
    tokenizer = real_tokenizer()
    if tokenizer is None:
        return
    decoder = ConstrainedDecoder(tokenizer)
    eos_id = int(tokenizer.eos_token_id)
    prefix_ids = tokenizer(ANSWER_PREFIX, add_special_tokens=False).input_ids
    answers = [(ANSWER_FORMS["room"], room) for room in ROOMS] + [(ANSWER_FORMS["person"], name)
                                                                  for name in (*CHARS, NOBODY)]
    answers += [(ANSWER_FORMS["number"], number) for number in ("0", "3", "12", "128")]
    for form, value in answers:
        full_ids = tokenizer(answer_target(value), add_special_tokens=False).input_ids
        assert full_ids[: len(prefix_ids)] == prefix_ids, "the answer prefix tokenizes the same inside a full answer"
        tokens = full_ids[len(prefix_ids):]
        for step, token in enumerate(tokens):
            assert token in decoder.allowed(form, decoder.text_of(tokens[:step]), eos_id), (value, step)
        assert decoder.text_of(tokens) == value + ANSWER_CLOSING
        assert decoder.allowed(form, decoder.text_of(tokens), eos_id) == [eos_id]
    assert not decoder.next_tokens(ANSWER_FORMS["number"], "1234"), "four digits are outside the form"


def test_real_tokenizer_random_walks_end_complete() -> None:
    tokenizer = real_tokenizer()
    if tokenizer is None:
        return
    decoder = ConstrainedDecoder(tokenizer)
    eos_id = int(tokenizer.eos_token_id)
    rng = random.Random(0)
    for walk in range(RANDOM_WALKS):
        form = list(ANSWER_FORMS.values())[walk % len(ANSWER_FORMS)]
        tokens: List[int] = []
        for _step in range(MAX_WALK_STEPS):
            choice = rng.choice(decoder.allowed(form, decoder.text_of(tokens), eos_id))
            if choice == eos_id:
                break
            tokens.append(choice)
        assert form.complete(decoder.text_of(tokens)), decoder.text_of(tokens)


def test_one_pass_constrained_on_the_tiny_model() -> None:
    runtime = method_fixture.tiny_runtime()
    if runtime is None:
        return
    spec = get_dataset("mmred")
    assert "constrained" in READOUTS and raises_value_error(make_reader, runtime, spec, readout="guided")
    with tempfile.TemporaryDirectory() as tmp:
        base = method_fixture.write_sample(Path(tmp))
        plain = make_reader(runtime, spec, readout="constrained", max_new=MAX_NEW)
        hooked = make_reader(runtime, spec, readout="constrained", max_new=MAX_NEW, hooks=True)
        try:
            assert plain.constrained is not None and plain.readout is None
            for answer_type, form in ANSWER_FORMS.items():
                sample = replace(base, meta={**base.meta, "atype": answer_type})
                raw = one_pass(plain, sample, ARMS["plain"]).raw
                assert raw.startswith(ANSWER_PREFIX) and form.complete(raw[len(ANSWER_PREFIX):]), raw
                parsed = spec.parse(raw)
                assert parsed is not None and (parsed in form.choices or (not form.choices and parsed.isdigit())), raw
                assert one_pass(plain, sample, ARMS["qfirst"]).raw.startswith(ANSWER_PREFIX)
            typed = replace(base, meta={**base.meta, "atype": "number"})
            assert raises_value_error(one_pass, hooked, typed, ARMS["fenced_qfirst"]), "dense fenced read refuses"
            assert raises_value_error(one_pass, hooked, typed, ARMS["gated"], fast=True), "batched read refuses"
            assert raises_value_error(one_pass, plain, base, ARMS["plain"]), "a row without atype has no form"
        finally:
            hooked.hooks.remove()


if __name__ == "__main__":
    test_answer_form()
    test_mmred_forms_follow_the_official_schemas()
    test_decoder_steps_on_a_stub_vocabulary()
    test_a_walk_that_prefers_forbidden_tokens_still_ends_allowed()
    test_real_tokenizer_accepts_every_allowed_answer()
    test_real_tokenizer_random_walks_end_complete()
    test_one_pass_constrained_on_the_tiny_model()
    print("ALL OK")
