# Multi-frame reasoning in video-LLMs: the literature as of 2026-12-15

Merged from three web searches run on 2026-12-15 (147 queries, about 130 papers opened). Full reports with every
table, arXiv id and verification tag: `outputs/multiframe/lit/SEARCH_document_2026-12-15.md` (papers that document
the failure), `SEARCH_explain_2026-12-15.md` (papers that explain it), `SEARCH_solve_2026-12-15.md` (papers that
try to fix it).

**Verification status.** Numbers were read through a web-fetch summariser, mostly from the first ~100k characters
of the arXiv HTML; several entries are abstract-only. Nothing here was checked against a PDF. Check every number
against the paper before it goes on a slide or into the paper.

## 1. What is documented

| finding | papers and numbers |
|---|---|
| Popular benchmarks mostly do not need several frames | single-frame-answerable questions 4.6-25.2 % per benchmark (Auditing VideoQA Benchmarks, 2612.02628); 53.6 % of 24,416 samples from 14 benchmarks solvable without vision or temporal context (Video-Oasis, 2603.29616) |
| Benchmarks built to need several moments show large human gaps | TOC-Bench 47.1 vs 89.3 (2605.09904); CLoVR-Bench 44.3 vs 88.6 (2612.09789); HERBench 42.1 vs 88.8 (2512.14870); EC-Bench counting 23.74 vs 82.97 (2603.29943) |
| Counting and ordering are the lowest cells inside one benchmark | TOC-Bench: counting 18.3, ordering 24.8, re-identification 91.3; VES-Bench: ordering 82.0, counting 45.0; HERBench: action counting 23.0, shot ordering 23.1 |
| Accuracy falls with the number of evidence items | hops 2 -> 4: GPT-5 49.77 -> 29.51 (LongVidSearch, 2603.14468); events 4 -> 8: GPT-4o 80.00 -> 51.67, humans 85.00 -> 80.00 (VECTOR); images 1 -> 6+: about 40 % -> below 15 % (OMIBench) |
| With only the right VISUAL evidence a gap remains | HERBench oracle frames 47.8-47.9 vs humans 95.7; EgoMemReason 39.6 -> 67.2 with oracle clips (2605.09874); Video-Oasis 35.0 -> 50.8 |
| With the evidence written as TEXT the gap closes | LongVidSearch golden clips as captions: 42.43 -> 100.00; VSTAT text transcriptions near-perfect (2606.03920); Video-Holmes text clues 92.0 vs video 45.0 |

Nobody in this set separates "the model cannot read each evidence frame" from "it reads each frame but cannot
combine them". HERBench and EgoMemReason assert the second without a per-frame control.

## 2. How the failure is explained (six schools, no agreement)

| school | anchor paper | strongest result | kind of evidence |
|---|---|---|---|
| Readout: the evidence is in the states but is not turned into the answer | RepProbe (2610.18844); Counting Events, Not Seeing Them (2611.09949) | a linear probe beats the model's own count at counts 14-20 (MAE 3.54 vs 13.43, Qwen3-VL-8B) | probing (video); causal only in multi-image (Seen but Unsaid, 2611.21539) |
| Accumulation: the tally breaks as items grow, even with the evidence given | Low Frequency Trap (2608.06361) | oracle keyframes: near-perfect to 5 events, 0.66 at 6, 0.57 at 8, near zero at 10+ (Gemini 3.6 Flash) | behavioural, one synthetic task, closed model |
| Dilution: attention to the evidence shrinks with distractors | Das et al. (2601.07812), multi-image; Length Is Cheap, Competition Is Not (2611.04169), text | two query images 75.0 % -> 12.5 % with 34 distractors | behavioural + a masking intervention; not video |
| Information flow: cross-frame information is combined in early layers | Map the Flow (2510.13251, ICLR 2026) | blocking cross-frame attention in layers 1-16 costs object counting 60.8 points | causal (attention knockout), 8-16 frames, no evidence-count axis |
| Perception: the encoder never delivers the temporal signal | TEMPURA (2612.11552); SVCBench (2603.12703) | frame-based encoders near chance on arrow of time at every layer; overlaying the count on the frames lifts 3.9 -> 81.8 | probing / input manipulation |
| Shortcuts and priors | Accuracy Without Grounding (2607.13305); CountVideoBench (2610.28356) | temporal order adds close to zero accuracy on MVBench-style questions for 16 models | behavioural |

Open debates: encoder side vs LLM side vs readout; whether distractor harm is partly a decoding artifact (Seeing
but Not Speaking, 2612.16174, on Qwen2.5-VL-7B: 83 % of the distractor effect disappears under forced-choice
readout); whether cross-frame attention among video tokens is needed (Map the Flow: yes; Das et al.: layers 12-23
can be masked with a gain).

## 3. How people try to fix it

| family | what it fixes | what stays broken | anchor result |
|---|---|---|---|
| Frame selection / token compression | retrieval, ordering | counting flat or worse | QViC-MF (2603.15167), VNBench: ordering 74.4 -> 80.0-81.8, counting 36.2 -> 29.8-32.0 |
| Agents and tools | missed evidence | counting errors barely move | AgentVidBench (2609.21386): counting-error tag 37.8 -> 29.3-31.9 per 100; CoMET-Agent (2606.15320): counting MAE 3.2 -> 2.8 |
| Explicit state or memory (trained) | largest counting gains in print | far from human level, no count-size or duration axis | StaMina (2609.35416): SVCBench 31.0 -> 44.9; periodic counting 0.0 -> 24.2 (humans 93.2) |
| Fine-tuning | in-domain cells, +4 to +27 points | no evidence beyond the trained count or length | MECoT (2512.08979): 4 events 23.0 -> 41.7, 8 events 0.3 -> 4.3 |
| Attention / position changes | retrieval | almost never tested on aggregation | exception (trained): Das et al. per-image mask, counting 29.7 -> 51.2 |
| Thinking, prompting, test-time compute | nothing for counting | counting | Low Frequency Trap: five prompt formats span 19.3-20.4 |

What stays broken everywhere: counts above roughly 5-12, evidence spread over many moments, and any demonstration
that a fix holds when the video is longer or the count larger than in training.

## 4. Where our work sits

- **Unclaimed, as far as these searches go:** accuracy against the number of evidence frames with distractors
  removed, split by the function the answer needs (pick one frame / compare totals / count), in a video model, with a
  causal test. No video paper uses that three-way split. No documenting paper reports an attention-share or a
  per-frame-readout measurement.
- **Nearest precedents to cite:** Low Frequency Trap (evidence-only input crossed with event count; counting only,
  closed model, no internals); Das et al. (evidence spread and distractor sweep for multi-image counting, with a
  masking intervention; not video); Targeted Retrieval (2609.38958; count x context length with head ablation; text).
- **Published counterpart of our fence cost:** Map the Flow (early cross-frame attention is needed for counting).
- **Close to our method, must be read in full:** Counting Events, Not Seeing Them (probe on frozen features writes
  per-slot symbols the model reads; counts up to 3, n = 60, fails on real video); MassVID (2612.10261, "m identical
  tokens = one token with +log m", the share-law algebra; full text not opened).
- **A possible objection to the gate's gain:** Seeing but Not Speaking (readout format changes the distractor
  effect). State the readout format (free generation, exact match) next to every gate number.
- **How our stored results line up with the field:** selection repairs retrieval and ordering and not high counts
  (same as QViC-MF); fine-tuning does not extrapolate in count or length (same as MECoT); an evidence-only residue
  on visual input (same as HERBench, EgoMemReason). What we add is the split of that residue by answer function and
  the measurements inside the model.

## 5. Wording that the literature supports

- Say "no method is shown to hold at higher counts or longer video than it was trained on, and none approaches human
  level", not "nothing repairs counting": trained state, mask or motion modules give 10-20 point in-domain gains.
- Say "selection repairs the part caused by distractors, for evidence that was sampled": oracle keyframes lift
  counting a lot when the events were never sampled (Low Frequency Trap 19.6 -> 68.6).
- Do not cite "Decoding the Pulse of Reasoning VLMs" (2603.04676): withdrawn by its author.
