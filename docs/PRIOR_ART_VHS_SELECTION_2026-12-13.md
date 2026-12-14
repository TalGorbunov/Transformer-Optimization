# Prior art check: three papers on Visual Haystacks against the paper's claims (2026-12-13)

Why: Tal asked (2026-12-13) whether the mechanism claim is trivial and whether three recent papers invalidate the
paper. Two reading subagents read the papers in full (local text extractions checked against the arXiv HTML) and
compared them with the five claims below. Quotes are theirs from the papers; anything marked "inference" is the
reader's own arithmetic or reading. **Before any sentence of this file goes into the paper, check it against the PDF.**

**Checked 2026-12-14 against the arXiv HTML (LaTeX source for Li et al.): no number, quote or equation form below
is wrong** (`outputs/mechanism/dataset_screen/LITCHECK_visual_haystacks_and_gains_2026-12-14.md`). To reword when
quoting: GAVR's head (21, 10) holds for its 4B / 8B models only (14B: (26, 36)); GAVR's N = 10 ladder below is from
its replication runs (main tables: joint 0.654 / 0.678, pointer 0.787 / 0.800, GAVR 0.834 / 0.866); the pointer
paper's top-5 heads are in layers 20, 21 and 23; ReToken's LVBench 40.6 -> 48.6 is the cached-100-frames setting
(raw 2 FPS: 58.0); Li's 27.86 -> 22.86 sits beside a 4-frame baseline of 17.14.

## Our claims, as given to the readers

- **C1 share law (measured inside the model):** the share of the answer position's attention mass on the k
  evidence frames follows k e^s / (k e^s + N - k); measured on attention mass at specific layers, two backbones,
  two datasets; the sink share is a fixed fraction; a three-group law fails.
- **C2 influence exponent:** flipping or ablating one evidence frame moves the answer-position state by an amount
  whose median falls as N^-alpha; the share law predicts the exponent; with the gate alpha is about 0.
- **C3 behavioural causal test:** readings T / E / P / O / G; the gate is a linear probe on the frozen model's own
  layer-20 state of each fenced frame, and the same frozen model re-reads the kept frames; G is flat in N and
  within 0.011 of O on VNBench; a position control shows the gain comes from removing frames.
- **C4 alternatives:** a 4x larger frozen model falls with N too; SigLIP top-k is below the gate; LoRA fine-tuning
  raises the level and keeps the slope.
- **C5 limits:** a decay in the count k remains; on natural video the oracle is flat in N and the simple probe
  recovers about half of its gain on an ordering task (which needs the exact evidence set); plain and gated reads
  lie on one curve against the number of non-evidence frames read.

## Paper 1: GAVR, "Stop Committing: A Verification View of Multi-Image Inference" (arXiv 2611.40510v1, 2026-11-30)

**What it is.** Still images only (Visual Haystacks single-needle, N = 2..50; ICIR-MCQ, 5-6 images); exactly one
evidence image per question; InternVL3.5-4B/8B/14B and Qwen3-VL-4B/8B, frozen; nothing trained. Step 1: one joint
pass, a "pointer head" (layer 21 head 10) ranks the images by attention mass from the anchor token. Step 2: the
top 5 are each verified alone ("does this image contain the anchor?", P(yes)). Step 3: the same frozen model
answers from the verified image alone. InternVL3.5-8B: joint 0.843 -> 0.535 (N = 2 -> 50), GAVR 0.881 -> 0.740.
At N = 10 on two 8B models: joint 0.661 / 0.682, pointer top-1 0.785 / 0.829, GAVR 0.823 / 0.855, single-image
oracle 0.888 / 0.900.

**Its dilution model (Eq. 5):** Delta_N = Delta_1 / (1 + (N - 1) rho), Acc_joint(N) = logistic(c Delta_N), where
Delta_1 is the answer logit margin on the target image alone and rho a per-distractor "leakage". It is postulated,
not derived ("Equation (5) is a model, not a law"), fitted to nothing (no value of rho, c or Delta_1 appears), and
no internal quantity is reported against N. It has no k (one target is hard-wired).
**Relation to C1 (inference):** at k = 1 our law is e^s / (e^s + N - 1) = 1 / (1 + (N - 1) e^-s): the same
functional form with rho = e^-s. The quantity differs (answer margin, not attention share) and so does the
evidence (assumed, not measured). A two-parameter fit of Eq. 5 to their own accuracy table works (RMSE 0.006-0.011).

**Closest sentences a reviewer could quote:**
1. Eq. 5 itself: the k = 1 form of the share law, stated before us.
2. "The mechanism is therefore not merely a better selector; it also removes a systematic readout deficit that
   grows with context size." (the same qualitative claim as C3, inferred from the model, not isolated by a control)
3. "the readout channel is protected: the same frozen model answers the same single-image question at the same
   resolution regardless of N, so the only N-dependence left in GAVR is the candidate pool"
4. "position is a minor factor relative to dilution" (order permutation at N = 10: weaker than a control that
   moves the evidence)

**What it does not have:** any internal measurement against N; k > 1, counting, ordering, video; an intervention
inside the model or an exponent; fitted parameters; an oracle curve over N; a selector that is flat in N; a large
model or fine-tuning comparison. **What it has that we lack:** an exact accuracy identity (coverage x verification
x readout) with a per-stage error budget; a verification step; zero trained parameters; five models of two families.

## Paper 2: ReToken, "Improving Long-Context VLMs with Visual Retrieval Token" (arXiv 2607.28627, v1 2026-07-30, v2 2026-10-06; arXiv comment "Accepted to NeurIPS 2026")

**What it is.** Images and video. Qwen3VL-8B and InternVL3.5-8B, frozen by default. One learnable token is appended
to the question; its final-layer output, through a learned projection, is compared (cosine) with each frame's mean
final-layer VALUE vector; the top K frames are kept; a second pass answers from the kept frames' cached key / value
states (no re-encoding). Trained with class-balanced BCE on 70,686 multi-image QA examples with per-image relevance
labels. Visual Haystacks single-needle, frozen Qwen3VL-8B: 87.8 -> 55.7 (C = 1 -> 100), with ReToken 87.8 -> 67.7.
At C = 50: plain 58.6, oracle ("GT cache") 80.7, SigLIP2 top-1 60.7, ReKV 51.2, ReToken 72.0. Zero-shot on long
video: LVBench 40.6 -> 48.6, Video-MME 65.1 -> 67.1.

**Its oracle rows.** "GT cache" = the true image's states as computed inside the full C-image context; "GT image" =
the true image encoded alone: 87.8 against 86.5 (C = 2) and 80.7 (C = 50). Their reading: "the image tokens have
attended to previous images, which are irrelevant in this case, picking up distracting information". So of the
29.2 points lost from C = 1 to 50, 22.1 return when the distractor tokens are removed from the read and 7.1 stay
inside the evidence image's own cached states (inference from their numbers; two values of C, one model).
**For us:** an encode-side effect of N that is separate from the dilution at the answer position. Our oracle and
gate re-encode the kept frames (and the scan is fenced), so they remove both effects; a plain read at large N
contains both, so the P - O gap is not purely read-side dilution. We should say so and, if possible, measure the
split.

**Closest sentences a reviewer could quote:**
1. "performance degrades as the number of distractors grows" (the phenomenon; behavioural, single needle)
2. The GT cache sentence above (degradation inside the model's states with C: a different mechanism from C1 / C2)
3. "ReToken substantially outperforms all baselines, retaining most of the GT Cache upper-bound accuracy at large
   context size (C=50)" (the same claim type as "G near O", weaker: 72.0 against 80.7, with a trained selector)
4. "Gains are largest when evidence is localized and nameable, and smaller when relevance depends on cross-frame
   or temporal structure rather than per-frame content." (our HERBench limit, stated without an oracle)
Also: "attention scores ... are unreliable for visual retrieval in pretrained VLMs" (their score is a pre-softmax
query-key product; C1 is post-softmax mass from the answer position at given layers: the paper must say so, or
the two read as contradictory).

**What it does not have:** any law in N; attention mass against N; more than one evidence item; counting or
ordering; a single-frame intervention; a selector flat in N; a position control; a large-model comparison.
**What it has that we lack:** zero-shot transfer of the selector from images to hour-long video; cache reuse with
a cost table; C up to 100; the key-vs-value diagnostic; the encode-side measurement; SigLIP2 / ReKV / MIRAGE
baselines; a venue acceptance.

## Verdict of the first reader, claim by claim (GAVR and ReToken)

| claim | status |
|---|---|
| C1 share law | **narrowed by GAVR**: the hyperbolic form for one evidence item is in print as a "stylized dilution model" of the answer margin. We cannot claim the form. What stands: the measurement on attention mass, the k term, the constants per backbone and dataset, the fixed sink share, the failed three-group law |
| C2 influence exponent | neighboured only: neither paper intervenes on a frame or measures a hidden state; ReToken's encode-side effect must be cited and separated |
| C3 gate + re-read ladder | **narrowed by both**: plain / internal-signal selector / oracle / same frozen model re-reading exists for single-needle image haystacks. Ours differs in: G flat in N and within 0.011 of O, k > 1, video, a position control that moves the evidence |
| C4 alternatives | partly shown: "external SigLIP selector below an internal-signal selector" is in ReToken's Table 2; a tuned variant that still falls with C is in its Table 3 without the claim. The 32B result and the level-against-slope statement are in neither |
| C5 limits | neighboured: no count decay, no oracle on natural video, no single curve |

Concurrency: GAVR is a v1 of 2026-11-30 (concurrent). ReToken dates from 2026-07-30 and carries "Accepted to
NeurIPS 2026" in its arXiv comment: prior work, not concurrent.

## Paper 3: "Heads That Write, Not Just Point" (arXiv 2611.04903v1, 2026-11-03; arXiv comment "Accepted to NeurIPS 2026")

**What it is.** Static images, one target image (k = 1). ICIR-MCQ (their COCO probe, N = 5-6) and Visual Haystacks
single-needle (N = 2..50). InternVL3.5-4B/8B, Qwen3-VL-4B/8B (appendix: LLaVA-OneVision-7B, Pixtral-12B,
InternVL3.5-14B), weights untouched. "Pointer" heads: per-head attention mass summed over each image, read at the
last token of the queried category (not at the answer position), used only as an argmax (retrieval R@1); the top
head is L21H10 on all four models (R@1 0.866-0.922 on ICIR-MCQ; 0.787-0.836 on Visual Haystacks at N = 10,
against CLIP 0.573, SigLIP 0.649). "Writer" heads: a probe on each head's value-weighted output. Causal test:
zero-ablating 5-30 heads; heads selected by both criteria cost the most accuracy.

**Against our claims (reader's verdict, verified in the text):**
- C1: not there. No attention share or mass against N, no functional form. The only internal quantity against N
  is the top head's argmax R@1: 0.947 / 0.914 / 0.860 / 0.787 / 0.677 (InternVL3.5-8B, N = 2 / 3 / 5 / 10 / 20).
- C2: not there. Head ablations only; no per-image influence, no exponent.
- C3: not there. No oracle, evidence-only or gated reading, no re-read, no position control. One adjacent
  sentence: "on Visual Haystacks the single head identifies the target image 11 to 16 points more often than the
  model answers the question correctly".
- C4: narrowed on one row: "A single attention head ... achieves higher per-image retrieval R@1 than standard
  external vision-language retrievers - CLIP, SigLIP, and Qwen3-VL-Embedding-8B."
- C5: not there; "multi-target grounding" is listed as future work.

**Hazards it raises for us:** (a) their top heads sit at layers 20-21 and InternVL3.5-8B is a shared backbone: our
per-head photographs can and should be compared with theirs; (b) their Table 10: read at the last prefill token,
the pointer set keeps only 0.34-0.61 of its R@1, so a reviewer may ask why we measure at the answer position and
not at the question's content token.

## Neighbours the second reader checked (primary sources)

| paper | what it states | measured inside a model against N? |
|---|---|---|
| Velickovic et al., "Softmax is not enough" (arXiv 2410.01104, ICML 2025) | Lemma 2.1: with bounded logit spread every attention coefficient is Theta(1/n); coefficients must disperse | toy head; Gemma 2B head entropy against length; language only; no evidence share |
| Ge et al., "What Should a Streaming Video Model Remember?" (arXiv 2606.16353, v2 2026-09-26, "NeurIPS 2026") | Proposition 2: E[alpha] >= r exp(mu_sig) / (exp(mu_sig) + (M - 1) exp(sigma^2 / 2)): **the C1 form at k = 1, for video, in the Qwen2.5-VL-7B setting** | derived, not measured (reader's report); **to be read in full: a third reader is on it** |
| Ghaffari et al., "Context Poisoning as Extreme-Value Attention Interference" (arXiv 2609.22101, 2026-08) | alpha = exp(S / tau) / (exp(S / tau) + sum exp(Z_i / tau)); the evidence margin must grow as sqrt(log N); text LLMs | attention measured only in an appendix (Gemma-3-4B, N = 20 / 50 / 100), no share fit |
| Barbero et al., "Transformers need glasses!" (arXiv 2406.04267) | representations become arbitrarily close as n grows; no rate in the number of distractors | behavioural + last-token representation difference; no attention share |
| Das et al., "More Images, More Problems?" (MIMIC; arXiv 2601.07812, Findings of ACL 2026) | descriptive: accuracy against the number of distractor images; a block-diagonal mask applied during LoRA fine-tuning | inter- against intra-image attention at 4 and 6 images, not against N |
| Sharma et al., "Losing visual needles in image haystacks" (arXiv 2406.16851) | "a striking logarithmic decay trend" of accuracy against visual context length | behavioural only |
| Li et al., arXiv 2611.24267 | a proposition on softmax dilution from historical visual tokens (search snippet) | unverified: body not read |

The reader found no 2025-2026 paper that fits a MEASURED attention-share formula in N for multi-image or video
models (four searches; limited by what they reached).

## Overall verdict (2026-12-13, before the third reader's report on Ge et al.)

**Not invalidated; the contribution list has to be redrawn.**

| claim | what can no longer be claimed | what still looks ours |
|---|---|---|
| C1 | the functional form. For one evidence item it is softmax algebra with a constant logit gap, and it is in print as theory or as a stylized model (Velickovic 2024, Ge et al. 2026, GAVR 2026, Ghaffari 2026) | the measurement on attention mass inside two frozen video-LLMs at N = 8..128; that the preference is constant in N (no sharpening); the k term; the fixed sink share and the failed three-group law |
| C2 | nothing found | the influence exponent, its prediction from the measured law, and alpha = 0 under the gate |
| C3 | "select inside a frozen model, then let it re-read" as an idea, and a plain / selector / oracle ladder (ReToken, GAVR; MIRAGE earlier) | a gate that is flat in N and within 0.011 of the oracle; several evidence frames; video; the position control that moves the evidence |
| C4 | "an in-model signal beats SigLIP at selection" (ReToken, pointer heads) | the 32B result; fine-tuning raises the level and keeps the slope |
| C5 | nothing found | the count decay after gating; the oracle on natural video; the exact-set requirement and the accuracy-against-false-frames curve |

**Must cite:** GAVR and Ge et al. next to the share law; Velickovic et al. as its theoretical skeleton; ReToken,
GAVR, MIRAGE next to the gate; the pointer-heads paper next to the layer-20 signal and the SigLIP row; ReToken's
encode-side result wherever the plain-against-oracle gap is interpreted.

**Open questions these papers put to our data:**
1. How much of our fall with N is on the encode side (evidence frames' states contaminated by earlier frames:
   ReToken's 7.1 of 29.2 points at C = 50) and how much on the read side (the share at the answer position)? Our
   oracle and gate re-encode, so they remove both; the plain-against-oracle gap mixes them.
2. Why the answer position (C1) and not the question's content token (pointer-heads Table 10)?
3. Do our layer-20 photographs on InternVL3.5-8B show their L20-L21 heads?

## Third reader: the papers that state the formula (read in full, 2026-12-13)

### Ge et al., "What Should a Streaming Video Model Remember?" (SelectStream; arXiv 2606.16353 v2, 2026-09-26, "NeurIPS 2026")

- Streaming video QA on a frozen Qwen2.5-VL-7B / Qwen3-VL-8B with TRAINED memory modules: frames are written into
  a latent memory graph; at query time M = 8 memory nodes are injected as M latent tokens. History is never re-read
  as frames.
- **Proposition 2 (Eq. 13):** E[alpha] >= r exp(mu_sig) / (exp(mu_sig) + (M - 1) exp(sigma^2 / 2)), for one
  relevant node that is among the M candidates with probability r. Softmax algebra plus Jensen. With r = 1 and
  s = mu_sig - sigma^2 / 2 it is e^s / (e^s + M - 1): **C1 at k = 1, as a lower bound** (the reduction is the
  reader's).
- **Nothing is measured inside the model:** no attention weight on evidence at any layer or context size; mu_sig
  and sigma are never estimated; constancy in M is not tested; no k; no sink. The paper: "The assumptions on r and
  mu_sig describe retrieval quality and evidence separability rather than architectural guarantees". The
  proposition is used as a motivating intuition; M = 8 is a hyperparameter. Their own sweep of M (2 .. 16) shows
  accuracy rising and saturating, not falling.
- Quotable against us: "Proposition 2 explains why compact query-conditioned retrieval can reduce evidence
  dilution: when the relevant evidence is included with reasonable recall, exposing fewer distractors increases the
  attention mass available to that evidence." and "if attention were computed over the full history, the same
  argument would replace M with the number of historical candidates, increasing the distractor term in the
  denominator."

### Li et al., "Look Closer, Look Back, or Wait" (ActiveForager; arXiv 2611.24267 v2, 2026-11-19)

- A streaming video agent on Qwen2.5-VL-7B / Qwen3-VL-8B, LoRA-tuned (not frozen). Recent frames are the protected
  content; appended historical tokens are the distractors; an attention mask hides them from each other and, when
  evidence was found, hides the recent tokens from the answer.
- **Its "dilution bound" is an identity:** alpha_naive = Z_rec / (Z_rec + Z_txt + Z_ret) = alpha_0 / (1 + alpha_0
  (L_ret / L_rec) rho), with rho DEFINED as the ratio of mean exponentiated affinities. Restricted to visual
  tokens it is L_rec / (L_rec + L_ret rho): **the C1 form including the count term** (k <-> L_rec, e^s = 1 / rho;
  the mapping is the reader's). It has empirical content only if rho is constant, which the paper neither states
  nor tests. Nothing is measured in any layer.
- With the text group it is a three-group partition with fixed logits, which implies a shrinking non-visual share
  as tokens are added: the opposite of our measured fixed sink fraction.
- Behavioural: naive 8-frame concatenation 49.14 against 51.41 with 4 recent frames only (OVO-Bench); 8 against 12
  history frames on Video-Holmes 27.86 -> 22.86.

### Ghaffari et al., "Context Poisoning as Extreme-Value Attention Interference in Long-Context Language Models" (arXiv 2609.22101 v1, 2026-08-12)

- Text only. One decisive item and N distractors with i.i.d. Gaussian logits; the bound is on ACCURACY through the
  maximum distractor logit: the evidence margin must grow as sigma sqrt(2 log N). Mean dilution appears in words
  only.
- **Measured inside a model, but not the evidence share:** Gemma-3-4B and Llama-3-8B, N = 20 / 50 / 100 distractor
  sentences, all layers and heads pooled; the quantity is the standardised log of the answer token's attention on
  each DISTRACTOR sentence; tested: Gaussianity (rejected), independence, the mean maximum against sqrt(2 log N).
  The attention on the evidence, a share, a fitted constant and constancy in N are not measured. Accuracy was
  100 % in those runs.
- **A text gate:** GPT-4.1, BM25 top-K, the kept documents re-read by the same model; on questions where the gate
  kept all gold support, raw accuracy falls 0.69 -> 0.595 (16K -> 512K tokens) "whereas gated accuracy remains
  near 0.71"; with recall held at 0.90 the gain is +0.070 [0.000, +0.140]. Quotable: "A perfect gate that reduces
  the candidate set from N to K changes the bound by replacing N with K." and "unless architecture or training
  increases the relevant margin with N, the attention mass on the relevant evidence eventually becomes too small."
- It offers a rival mechanism (the largest distractor, not the mean): the paper must say why mean dilution
  explains our data.

## Final verdict on the share law, point by point (third reader; verified unless marked)

| point | status |
|---|---|
| the functional form | **not claimable as new.** Ge Eq. 13 is the k = 1 form as a lower bound; Li's identity gives the count-weighted form; GAVR postulates it for the answer margin. Present it as standard softmax dilution and cite all three plus Velickovic et al. |
| measuring it on attention mass | **still ours.** Ge and Li measure nothing; Ghaffari measures standardised distractor scores on text models, never the evidence share. A per-layer / per-head evidence-share measurement at N = 8..128 on video models is not in any of the papers read |
| constancy of the preference in N | **still ours, and it is the empirical content.** Ge assumes the margin, Ghaffari states it as a condition, Li never constrains rho; none tests it |
| the k term | the algebra is not new (Li, under the reader's mapping); **the measured dependence on k is** |
| the link to a causal influence exponent | **entirely ours.** No paper has a single-item ablation against N, an exponent, or its prediction from a measured share |

And for the gate: "hide the distractors, let the same model re-read, accuracy holds" has a text precedent
(Ghaffari, weak statistics) and streaming-video precedents with trained modules (Ge, Li) beside the image ones
(MIRAGE, ReToken, GAVR). Not found anywhere: flatness in N on a frozen video reader behind a probe on its own
states, and alpha = 0 under the gate.

## Bottom line (2026-12-13)

The paper is not invalidated. Its claim has to be worded as: softmax dilution is the standard picture and several
recent papers assume it; **we measure it** inside two frozen video-LLMs (the preference is constant in N: it does
not sharpen as frames are added), **tie it to a causal exponent**, and show **what changes the slope and what does
not** (removing frames does; scale and fine-tuning do not; position does not), for several evidence frames and
video, with the count dependence and natural-video selection as stated limits.
