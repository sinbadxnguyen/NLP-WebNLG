# Part A — Transformer Encoder–Decoder Trained from Scratch (report draft)

*Draft for the group IEEE report (sections IV-A, IV-C, V and VI, Transformer parts). Numbers come
from `Task_A/results/` and are reproducible with the commands in `Task_A/README.md`.
Figures: Fig. 1 `figures/architecture.png`, Fig. 2 `figures/loss_all.png`.*

---

## IV-A. Transformer Base Architecture

**Task formulation.** Text-to-triples is cast as sequence-to-sequence generation. The source is
the English text $x$; the target $y$ is the set of gold triples linearised as

`<S> subject <P> predicate <O> object <S> subject <P> ...`

with entity and relation strings copied verbatim from WebNLG (e.g. `Aarhus_Airport`). The decoded
string is split back on the three markers; duplicate triples are removed, and the output is flagged
as *malformed* when text lies outside a triple, a field is empty, or no triple can be read.

**Tokenizer.** A byte-level BPE tokenizer (HF `tokenizers`) is trained **only on the training split**
(source texts and linearised targets), with 7 reserved tokens (`<pad>`=0, `<bos>`=1, `<eos>`=2,
`<unk>`=3, `<S>`, `<P>`, `<O>`) and a requested size of 16k; merges stop at 14,781 types because
of the minimum frequency of 2. Byte-level coding gives no `<unk>` on validation or test. Encoder and
decoder share one vocabulary.

**Model.** We implement the Transformer of Vaswani et al. [1] in PyTorch. Every component is
hand-written; `nn.Transformer`, `nn.TransformerEncoder/Decoder`, `nn.MultiheadAttention`, PyTorch's
fused attention and `nn.LayerNorm` are not used (a unit test greps the source to enforce this).
Fig. 1 shows the block diagram.

*Embeddings and positional encoding.* Token ids are mapped by a shared matrix
$E\in\mathbb{R}^{|V|\times d}$ scaled by $\sqrt{d}$, and a fixed sinusoidal encoding is added:

$$PE_{(pos,2i)}=\sin\!\big(pos/10000^{2i/d}\big),\qquad PE_{(pos,2i+1)}=\cos\!\big(pos/10000^{2i/d}\big).$$

*Scaled dot-product attention.*
$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}}+M\Big)V,$$
where $M_{ij}=-\infty$ for blocked positions. The **padding mask** blocks key positions holding
`<pad>`; the decoder self-attention adds the **causal mask** ($j>i$ blocked) so position $i$ only
sees $y_{<i}$.

*Multi-head attention.* $\mathrm{MultiHead}(Q,K,V)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O$,
$\mathrm{head}_i=\mathrm{Attention}(QW_i^Q,KW_i^K,VW_i^V)$, with $h=8$ and $d_k=d_v=d/h=64$. It is
used as encoder self-attention, masked decoder self-attention, and **encoder–decoder
cross-attention** (queries from the decoder, keys/values from the encoder output $M$).

*Feed-forward network.* $\mathrm{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2$ with inner size $d_{ff}=2048$.

*Residual connection and layer normalisation.* Each sub-layer is wrapped as
$x\leftarrow\mathrm{LayerNorm}(x+\mathrm{Dropout}(\mathrm{Sublayer}(x)))$ (post-LN, as in [1]), with
$\mathrm{LayerNorm}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta$ computed over the
feature dimension (statistics in fp32 for mixed precision).

*Output projection.* The decoder state is projected to vocabulary logits with the transposed
embedding matrix plus a bias (weight tying [1]), followed by a softmax.

**Configuration (baseline = Transformer-base).** $N=6$ encoder and 6 decoder layers, $d=512$,
$h=8$, $d_{ff}=2048$, dropout 0.1, label smoothing 0.1 — 51.7 M parameters with the 14.8k vocabulary.

**Training.** Teacher forcing: the decoder reads `<bos>` $y_1\dots y_{n}$ and is trained to predict
$y_1\dots y_n$ `<eos>` with label-smoothed token cross-entropy (padding positions ignored). Adam
($\beta_1=0.9$, $\beta_2=0.98$, $\epsilon=10^{-9}$) with the schedule of [1],
$lr=d^{-0.5}\min(step^{-0.5},\,step\cdot warmup^{-1.5})$, warm-up 4,000 updates, gradient clipping 1.0,
batches of 64 texts grouped by length, mixed precision. The checkpoint with the best validation
micro-F1 (greedy decoding) is kept; training stops after 40 epochs or 8 evaluations without gain.

**Inference.** Autoregressive decoding from `<bos>` until `<eos>` (max 256 tokens), either greedy or
batched beam search with the length penalty $lp(y)=((5+|y|)/6)^{\alpha}$, $\alpha=0.6$.

## IV-C. Improvements of the From-Scratch Model

The baseline reaches 0.77 micro-F1 on validation but only 0.23 on test. Error analysis (Sec. VI)
traced the gap to entity memorisation; the three changes below target it.

**(1) `<U>` entity format.** WebNLG writes entities with underscores (`Ciudad_Ayala`) while texts
use spaces ("Ciudad Ayala"), so BPE splits the two differently and the decoder cannot reuse the
sub-words it reads in the source. In the target we replace each `_` by a special token `<U>`
(`Ciudad<U> Ayala`), which makes the entity sub-words identical to the source; markers are glued to
the preceding word to avoid stray space tokens. The mapping is lossless on all 38,872
train/validation/test triple sets.

**(2) Copy mechanism (pointer-generator [2]).** On top of the final decoder state $h_t$ we add
$$a_t=\mathrm{softmax}\big(h_tW_q(MW_k)^\top/\sqrt{d}\big),\quad c_t=a_tM,\quad
p_{gen}=\sigma\big(w^\top[h_t;c_t]+b\big),$$
$$P(w)=p_{gen}\,P_{vocab}(w)+(1-p_{gen})\sum_{j:x_j=w}a_{t,j},$$
so a token can be produced either from the vocabulary or by pointing at a source position. The head
returns $\log P$, so cross-entropy, greedy and beam search are unchanged.

**(3) Entity-substitution augmentation.** The 35,426 training texts mention only 3,210 distinct
entities, each about 65 times. Every epoch, half of the training texts get an extra copy in which
each entity whose surface form occurs verbatim in the text (74% of mentions) is replaced, with
probability 0.7, consistently in the text and in the triples by another training entity, a random
1–3-word name built from training words, or a random number of the same format. The new names
cannot be recalled from memory, so the model is pushed to read them from the input. During these
runs we also decode a fixed entity-substituted copy of the validation set ("val-aug") and keep the
epoch with the best mean of the two validation micro-F1 scores. Only training and validation data
are used.

## V. Experiments & Results (Transformer part)

**Data.** WebNLG+ 2020 English (GEM release): 35,426 training texts (one per lexicalisation),
1,667 validation and 1,779 test texts (first reference of each entry). IDs, texts and triples are
identical to those used for the pretrained model (checked line by line against `Task_B/webnlg.py`).
Validation shares 99.2% of its triples with training, test only 36.6%; test also contains three
domains absent from training (Film, MusicalWork, Scientist: 813 texts, 46% of test).

**Setup.** One NVIDIA Tesla T4 (16 GB) on Kaggle, PyTorch 2.11 (CUDA 13.0), Python 3.13, seed 42.
Maximum lengths: 256 source / 256 target / 256 generated tokens (longest training source 85,
target 159 tokens — nothing is truncated).

**Scoring.** Micro P/R/F1 on full triples (subject, predicate and object must all match),
duplicates counted once, order ignored; macro-F1 per text, exact-set accuracy, and rate of malformed
outputs; a malformed output counts as an empty prediction. Our scorer gives identical numbers to the
group scorer on every prediction file.

**Table I — Runs (strict scoring, greedy unless stated).**

| Run | Change | Params | Best epoch | Train time | Val F1 | Val-aug F1 | Test F1 | Test F1 (beam) |
|---|---|---|---|---|---|---|---|---|
| base | Transformer-base | 51.7 M | 39 | 4 h 59 m* | 0.773 | 0.033 | 0.227 | 0.230 (b5) |
| uscore | + `<U>` format | 50.9 M | 38 | 1 h 14 m | 0.787 | 0.034 | 0.234 | 0.247 (b5) |
| copy | + `<U>` + copy head | 51.4 M | 30 | 2 h 14 m | 0.759 | 0.030 | 0.224 | 0.240 (b5) |
| **aug_uscore** | + `<U>` + augmentation | 50.9 M | 34 | 1 h 59 m | **0.833** | 0.089 | **0.242** | **0.251 (b3)** |
| aug_copy | + `<U>` + copy + augmentation | 51.4 M | 40 | 3 h 30 m | 0.802 | **0.202** | 0.219 | 0.233 (b5) |

\* The baseline ran with bf16 autocast, which the T4 only emulates; the other runs use fp16
(about 3× faster per epoch: 82–99 s instead of 260–500 s). Augmented runs see ~50.6k training
examples per epoch instead of 35.4k. Val-aug = the entity-substituted validation set (Sec. IV-C).
Full precision/recall/macro-F1/exact-set tables for beams 1/3/5: `results/summary.md`.

**Decoding.** Beam search gives small but consistent gains over greedy (e.g. uscore test F1
0.234 → 0.247 with beam 5) at 5–8× the decoding time; beam 3 and 5 are within 0.001 of each other.

**Loss curves.** Fig. 2 (`figures/loss_all.png`, `text2triples/plot_loss.py`) shows the
label-smoothed training loss per update, train/validation token NLL per epoch and validation F1 for
all five runs. The augmented runs have a higher training loss (their extra examples contain names
that cannot be predicted from memory) but reach the highest validation F1; no run diverges or
over-fits within 40 epochs.

**Final configuration.** Following the group rule, the run and the beam size are chosen by
micro-F1 on the original validation set among 5 runs × beam {1, 3, 5}. The winner is
**aug_uscore with beam 3** (validation 0.8465; beam 5 0.8462, aug_copy beam 5 0.822), i.e. the
`best.pt` of epoch 34. Its test scores (Table II) are the ones handed to the joint evaluation
(`results/A_for_C_test.jsonl`, 1,779 lines; model card `results/A_model_info.md`).

**Table II — Final model on test (aug_uscore, beam 3, strict scoring).**

| Subset | Texts | Micro P | Micro R | Micro F1 |
|---|---|---|---|---|
| All | 1,779 | 0.254 | 0.249 | **0.251** |
| Seen domains | 966 | | | 0.437 |
| Unseen domains (Film, MusicalWork, Scientist) | 813 | | | 0.006 |
| 1 gold triple | 369 | | | 0.040 |
| 2 gold triples | 349 | | | 0.213 |
| ≥3 gold triples | 1,061 | | | 0.278 |

Macro-F1 0.218, exact-set accuracy 0.059, malformed outputs 0.8% (15 texts).

**Experiments not run.** Pre-LN residual blocks with dropout 0.3 (`configs/prenorm.json`) are
implemented and unit-tested but were not trained, for lack of GPU time (Kaggle allows two GPU
sessions at a time and each run takes 1.2–3.5 h). Larger beams (8), other length penalties,
a smaller model and several seeds were not tried either; all numbers come from a single seed (42).

## VI. Discussion & Error Analysis (Transformer part)

**Memorisation instead of extraction.** On the 966 test texts from seen domains the baseline
reaches 0.40 F1, on the 813 texts from unseen domains 0.005. There, only 5% of the entities it
outputs occur in the input text, and subject recall is 0.02: the model writes fluent, well-formed
triples about training entities that have nothing to do with the input, e.g.

> *"Olga Bondareva died on December 9, 1991."* → `(Ariane_5, maidenFlight, 1913-09-01)`
> *"The Darlington town has an area code of 01325."* → `(Ahmet_Ertegun, codenCode, "80002709")`

With each training entity seen ~65 times, recalling an entity sequence learned with its
relations is easier for a randomly initialised model than learning to copy spans; validation does
not reveal this because 99% of its triples are already in the training set.

**Copy head.** The pointer-generator raises the share of predicted entities found in the text
(5% → 18% on unseen domains) but the copied spans are scrambled (e.g. `area_Petersburg`,
`Saint-09-03`) and malformed outputs rise from 0.3% to 10.6%: with every training entity in the
vocabulary, nothing forces $p_{gen}$ and the copy attention to align precisely.

**Entity augmentation.** Augmentation helps on every measure where entities change but the domain
does not. Entity-substituted validation F1 rises from 0.03 to 0.09 (aug_uscore) and to 0.20 with the
copy head (aug_copy): the two are complementary, since augmentation removes the reward for recalling
names and the copy head gives a way to write names never seen. It also lowers malformed outputs of
the copy model from 10.6% to 0.7% (greedy test), raises seen-domain test F1 for `<U>` from 0.403 to
0.424, and raises relation recall on unseen domains from 0.14 to 0.28 (aug_copy). Yet F1 on the
three unseen test domains stays at 0.006 for every run. Substituted names inside *known* relation
patterns (val-aug) are not the same problem as unseen domains: 37% of their 2,312 gold triples use a
relation that never occurs in training (e.g. `runtime`, `producer`, `writer`, `musicComposer`), and
the rest combine new entities with new sentence patterns, so whole triples are rarely right even when
one entity is copied correctly. aug_copy is the best model on val-aug but not on the original
validation set or on test: val-aug rewards copying, while test is dominated by seen-domain texts,
where recalling memorised entities still works and aug_uscore is stronger (0.424 vs 0.379
seen-domain F1, greedy).

**Prediction examples.** Table III shows test predictions of the final model (more in
`results/examples.md`, produced by `tools/examples.py`). 104 test texts are fully correct (88 of
them with two or more triples), 99 of them from seen domains; partly correct outputs usually miss
or swap one argument; on unseen domains the model often keeps the right relation, sometimes the
right object, but replaces the subject by a training entity.

**Table III — Examples (final model, test).**

| Text | Gold | Predicted |
|---|---|---|
| Alan Shepard, born in New Hampshire on Nov 18, 1923, died in California. | (Alan_Shepard, birthDate, "1923-11-18"), (Alan_Shepard, deathPlace, California), (Alan_Shepard, birthPlace, New_Hampshire) | same 3 triples ✓ |
| Hypermarcas is a company founded on January 1, 2001, that produces cosmetics. | (Hypermarcas, foundingDate, 2001-01-01), (Hypermarcas, product, Cosmetics) | (Hypermarcas, foundingDate, 2001-01-01) ✓, (Hypermarcas, product, **Drugs**) ✗ |
| The dessert, Binignit, comes from the Philippines. | (Binignit, country, Philippines), (Binignit, course, Dessert) | (Binignit, course, Dessert) ✓, (**Dessert**, country, Philippines) ✗ |
| Cyril Frankel was born in the UK. *(Film, unseen)* | (Cyril_Frankel, birthPlace, United_Kingdom) | (**Frank_de_Boer**, birthPlace, United_Kingdom) ✗ |
| Nurhan Atasoy was born in Reşadiye. *(Scientist, unseen)* | (Nurhan_Atasoy, birthPlace, Reşadiye) | (**R.S.C._R._Pogson**, birthPlace, **R.S.C._Anderlecht**) ✗ |

**Number of triples.** Test F1 grows with the number of gold triples (1: 0.04, 2: 0.21, ≥3:
0.28 for the final model), largely because 65% of the single-triple test texts come from unseen
domains, against about 40% of the longer ones.

**Format errors.** The linearised format is learned almost perfectly without the copy head
(0.06–0.3% malformed outputs for the baseline, 0.8–1.7% with `<U>`). For the final model 13 of its
15 malformed outputs are *empty*: beam search sometimes ends a hypothesis with `<eos>` at the first
step, and with the length penalty this empty hypothesis can outscore poor full-length ones (greedy
decoding never produces it). Forbidding `<eos>` before the first triple would remove these cases;
we did not change the decoder after selection so that the submitted outputs stay those of the
chosen configuration.

**From scratch vs. pretrained.** A 52 M-parameter model trained on 35k sentences has no prior
knowledge of entity names, numbers or dates and must learn English, the relation inventory and the
output format at once; a pretrained LLM starts with sub-word knowledge of names and a strong copy
bias from pre-training, which is exactly what fails here.

## References

[1] A. Vaswani et al., "Attention is all you need," in *Proc. NeurIPS*, 2017.
[2] A. See, P. J. Liu, and C. D. Manning, "Get to the point: Summarization with pointer-generator
networks," in *Proc. ACL*, 2017.
[3] R. Xiong et al., "On layer normalization in the Transformer architecture," in *Proc. ICML*, 2020.
[4] Y. Wu et al., "Google's neural machine translation system," arXiv:1609.08144, 2016.
[5] T. Castro Ferreira et al., "The 2020 bilingual, bi-directional WebNLG+ shared task," in *Proc.
WebNLG+*, 2020.
