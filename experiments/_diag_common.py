"""Shared pieces of the DIAG instruments (probe_hahn.py, probe_attention.py). Everything here is eval-only and
knows no dataset and no backbone by name: the dataset says what a row's answer vocabulary, answer-row prefix,
strata and flip pair are (core.data.DatasetSpec.answer_labels / answer_prefix / stratum / flip_pair), the backbone
how a prompt is encoded (core.backbones.base.encode).

  * ProbeItem / probe_item: one row as a probe forwards it (frames, user text, evidence labels, the answer
    vocabulary with its first-token ids, the teacher-forced prefix); encode_item puts it through the template.
  * first_token_ids / label_index / margin_of: the first-token margin over a closed answer vocabulary.
  * block_masses / rank_auc: what the photograph does with one attention row. The row itself comes from
    core.attention.AttentionRows (until 2026-12 from QKCapture + row_attention here: Qwen2.5-VL only, frozen in
    legacy/v3/experiments/_diag_common.py and, as the parity reference, in tests/test_attention.py).

The one-frame flip pairs lived here until 2026-12 (restructure step R11): MMReD's are core/data/mmred_flips.py,
the video ablation pair is core.data.videoqa.VideoMCQ.flip_pair.
Twins: legacy/v1/scripts/sparse/probe_attn_photo.py (photograph), probe_hahn_gated.py (pairs). The
temperature / log-N scaling knobs of the D3 cells live in legacy/v2/experiments/_diag_common.py.
Hidden-state layer numbers follow the legacy convention (see probe_hahn).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
import torch

from core.backbones import base as bb
from core.data import DatasetSpec, Sample
from core.prompt import build_messages


@dataclass(frozen=True)
class ProbeItem:
    """One row as a probe forwards it: its frames and user text, the evidence labels, and the first-token answer
    vocabulary (labels with their token ids; gold_index None = the gold has no label, e.g. an MMReD count >= 10).
    The answer row is the last position after `prefix_ids` (the dataset's teacher-forced answer prefix)."""
    qid: str
    qtype: str
    frames: List[Any]
    question: str
    evidence: Optional[FrozenSet[int]]
    gold: str
    labels: List[str]
    vocab_ids: List[int]
    gold_index: Optional[int]
    system_prompt: Optional[str]
    prefix_ids: List[int]

    @property
    def k(self) -> int:
        return len(self.evidence)


# ------------------------------------------------------------------ answer vocabulary + margins

def first_token_ids(labels: Sequence[str], tokenizer: Any) -> List[int]:
    """The first token of each label as the answer row emits it (the bare label: a digit, a room, a person, an
    option letter). The ids must be pairwise distinct, or a first-token margin would not identify the answer."""
    ids = [int(tokenizer(label, add_special_tokens=False).input_ids[0]) for label in labels]
    assert len(set(ids)) == len(ids), f"first tokens collide: {list(zip(labels, ids))}"
    return ids


def label_index(gold: str, labels: Sequence[str]) -> Optional[int]:
    """Where the gold sits in the vocabulary; None when it has no label (a count of two digits)."""
    stripped = str(gold).strip()
    return list(labels).index(stripped) if stripped in labels else None


def margin_of(vocab_logits: np.ndarray, gold_idx: int) -> Tuple[float, int]:
    """logit(gold) - max logit over the other labels; argmax index."""
    other = np.delete(vocab_logits, gold_idx)
    return float(vocab_logits[gold_idx] - other.max()), int(np.argmax(vocab_logits))


# ------------------------------------------------------------------ rows -> items -> model inputs

def probe_item(spec: DatasetSpec, sample: Sample, tokenizer: Any, frames: Optional[List[Any]] = None) -> ProbeItem:
    """The sample as a ProbeItem. `frames` replaces the sample's own images (a flip probe's edited member)."""
    labels = spec.answer_labels(sample)
    prefix_ids = list(tokenizer(spec.answer_prefix, add_special_tokens=False).input_ids) if spec.answer_prefix else []
    return ProbeItem(qid=sample.qid, qtype=sample.qtype, frames=spec.frames(sample) if frames is None else frames,
                     question=spec.question_text(sample), evidence=sample.evidence, gold=sample.answer,
                     labels=labels, vocab_ids=first_token_ids(labels, tokenizer),
                     gold_index=label_index(sample.answer, labels), system_prompt=spec.system_prompt,
                     prefix_ids=prefix_ids)


def encode_item(item: ProbeItem, bspec: Any, processor: Any, layout: str, device: Any,
                frames: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """The item's prompt through the backbone's template (core.prompt.build_messages + core.backbones.encode), plus
    the teacher-forced prefix when the item has one; the last position's next token is the answer's first.
    `frames` replaces the item's own (the members of a flip pair share everything but their frames)."""
    shown = item.frames if frames is None else frames
    messages = build_messages(shown, item.question, layout=layout, system_prompt=item.system_prompt)
    enc = bb.encode(bspec, processor, messages, device)
    if item.prefix_ids:
        prefix = torch.tensor([list(item.prefix_ids)], dtype=enc["input_ids"].dtype, device=enc["input_ids"].device)
        enc["input_ids"] = torch.cat([enc["input_ids"], prefix], dim=1)
        enc["attention_mask"] = torch.ones_like(enc["input_ids"])
    return enc


# ------------------------------------------------------------------ attention rows

def block_masses(w: torch.Tensor, blocks: Sequence[Tuple[int, int]]) -> torch.Tensor:
    """[H, n_blocks] mass per frame block."""
    return torch.stack([w[:, a:b].sum(-1) for (a, b) in blocks], dim=1)


def rank_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC with tie correction (ties count 0.5)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=np.float64)
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))
