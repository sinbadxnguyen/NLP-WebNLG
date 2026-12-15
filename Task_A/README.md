# Part A — Transformer encoder–decoder from scratch for Text-to-Triples (WebNLG+ 2020)

Input: an English text. Output: the set of `(subject, predicate, object)` triples it expresses.
Everything in the architecture is hand-written in PyTorch following Vaswani et al. (2017);
`nn.Transformer*`, `nn.MultiheadAttention`, fused attention and `nn.LayerNorm` are **not** used
(`tests/sanity_check.py` checks it).

## Layout

| file | what it does | task |
|---|---|---|
| `text2triples/data.py` | load WebNLG (HF `GEM/web_nlg`, config `en`, or member C's JSONL), linearise / parse triples, `Dataset`, shift-by-one `collate`, length-bucketed sampler | A1, A2 |
| `text2triples/tokenizer.py` | byte-level BPE trained on the **train split only**; exports `special_tokens.json` (PAD/BOS/EOS ids) for C | A1 |
| `text2triples/model.py` | embedding, sinusoidal positional encoding, scaled dot-product attention, multi-head (self / masked / cross) attention, FFN, residual + LayerNorm, encoder, decoder, output projection, padding & causal masks | A2, A3 |
| `text2triples/decoding.py` | greedy and batched beam search (length penalty) | A3, A5 |
| `text2triples/train.py` | teacher forcing, label-smoothed cross-entropy, Adam + Noam warm-up, AMP, best checkpoint on validation, CSV logs, `run_info.json` | A4 |
| `text2triples/predict.py` | decode a split with one or several beam sizes, write predictions (id + raw output) and scores | A4, A5 |
| `text2triples/metrics.py` | micro P/R/F1 (full triple), macro F1 per text, exact-set accuracy, parse-error rate, breakdown by #triples and category | A4 |
| `text2triples/plot_loss.py` | loss / F1 curves for the report | A6 |
| `text2triples/augment.py` | entity-substitution data augmentation (improvement) | A5 |
| `tests/sanity_check.py` | masks, shift, parser, metrics, `<U>` format, copy head, overfit-4-examples test, forbidden-module check (49 checks) | A3, A4 |
| `tools/make_kaggle_notebook.py` | builds a self-contained Kaggle notebook (all source files embedded with `%%writefile`) and its `kernel-metadata.json` | — |
| `tools/error_analysis.py` | seen vs unseen domains, entity/relation recall, parse-error kinds, side-by-side examples | A6 |
| `results/<run>/` | logs, `run_info.json`, loss plot, metrics and test predictions (greedy) of each Kaggle run | A4–A6 |

## Run on Kaggle (how every result here was produced)

```powershell
pip install kaggle      # then put your Kaggle API token in ~/.kaggle/access_token
python tools/make_kaggle_notebook.py --username <kaggle-user> --run base --out kaggle/base
kaggle kernels push -p kaggle/base --accelerator NvidiaTeslaT4
kaggle kernels status <kaggle-user>/nlp-text2triples-parta-base
kaggle kernels output <kaggle-user>/nlp-text2triples-parta-base -p kaggle_results/base
```

Use `--run <name> --extra "<train options>"` for the improvement runs, e.g.
`--run copy --extra "--split_underscore --copy --eval_gen_start 6 --eval_gen_every 2"`.
The notebook installs `tokenizers`/`datasets`, runs the sanity checks, trains, decodes validation and
test with beam 1/3/5 and plots the loss. Checkpoints (`best.pt`, ~200 MB) stay in the Kaggle output
and are not committed.

## Output format agreed with the group

Target sequence (decoder side), entity/relation strings copied verbatim from WebNLG:

```
<S> Aarhus_Airport <P> runwayLength <O> 2776.0 <S> Aarhus_Airport <P> elevationAboveTheSeaLevel_(in_metres) <O> 25.0
```

`parse_triples` splits on `<S>/<P>/<O>`, removes duplicates and flags the output as a
**parse error** if there is text outside a triple, an empty field, or no triple at all.

Prediction files (`runs/<run>/predictions/<split>_beam<k>.jsonl`), one JSON per line:

```json
{"id": "web_nlg_en-test-17", "text": "...", "category": "Airport",
 "gold": [["s","p","o"], ...], "raw_output": "<S> ... <P> ... <O> ...",
 "pred": [["s","p","o"], ...], "parse_ok": true}
```

Member C can re-score `raw_output` with the official scorer.

If C provides data files, put them in a folder as `train.jsonl`, `validation.jsonl`, `test.jsonl`
with fields `id, text, triples, category` and pass `--data_dir <folder>`; otherwise the code
downloads `GEM/web_nlg` itself (validation/test use the first reference text of each entry).

## Run

```bash
pip install -r requirements.txt          # torch with CUDA on the GPU machine
python tests/sanity_check.py             # ~1 min on CPU

# tokenizer only (prints vocab size and special ids for member C)
python -m text2triples.tokenizer --out runs/tokenizer --vocab_size 16000

# baseline Transformer-base
python -m text2triples.train --config configs/base.json --out runs/base
# improvement: Pre-LN + dropout 0.3
python -m text2triples.train --config configs/prenorm.json --out runs/prenorm

# choose decoding on validation, then export test
python -m text2triples.predict --run runs/base --split validation --beam_sizes 1,3,5,8
python -m text2triples.predict --run runs/base --split test --beam_sizes 5

python -m text2triples.plot_loss runs/base runs/prenorm --out figures/loss.png
```

Every CLI option can also be put in the JSON config; command-line values win.
`--resume` continues from `last.pt`.

## Baseline configuration (Transformer-base)

| item | value |
|---|---|
| layers | 6 encoder + 6 decoder, post-LN |
| d_model / heads / d_ff | 512 / 8 / 2048 |
| dropout, label smoothing | 0.1, 0.1 |
| embeddings | shared source/target/output (tied), scaled by √d_model |
| tokenizer | byte-level BPE, 16k, trained on train split only |
| max source / target / generation length | 256 / 256 / 256 tokens |
| optimiser | Adam β=(0.9, 0.98), ε=1e-9, Noam schedule, warm-up 4000, grad clip 1.0 |
| batch | 64 texts, length-bucketed |
| selection | best validation micro-F1 (greedy), early stop patience 8 |
| seed | 42 |

`run_info.json` records the parameter count, hardware, AMP type, max lengths seen,
truncation counts, best epoch and total training time; `epoch_log.csv` / `train_log.csv`
hold the loss curves.

## Baseline result (Kaggle, Tesla T4, 40 epochs, 4 h 59 min, best epoch 39)

| split | decoding | micro P | micro R | micro F1 | macro F1 | exact-set | parse errors |
|---|---|---|---|---|---|---|---|
| validation | greedy | 0.846 | 0.713 | 0.774 | 0.742 | 0.330 | 0.1% |
| validation | beam 3 | 0.861 | 0.707 | 0.776 | 0.747 | 0.331 | 0.1% |
| test | greedy | 0.235 | 0.220 | 0.227 | 0.196 | 0.028 | 0.3% |
| test | beam 5 | 0.250 | 0.214 | 0.231 | 0.196 | 0.028 | 0.1% |

Why validation and test differ so much: 99.2% of validation triples already occur in
the training set, against 36.6% of test triples (no full triple set of either split
occurs in train). Test also contains three domains absent from training (Film,
MusicalWork, Scientist, ~46% of test) where the baseline scores ~0 F1: it reproduces
memorised training entities instead of reading names from the input.

## Improvements tried (task A5)

0. **`<U>` entity format** (`--split_underscore`): `Ciudad_Ayala` is written as
   `Ciudad<U> Ayala` in the target, so its BPE pieces are the same as in the text
   (`ĠCiudad ĠAyala`). Lossless on all 38,872 train/validation/test triple sets. Markers are glued to
   the previous word to avoid useless space tokens.
1. **Copy mechanism** (`--copy`, `configs/copy.json`): pointer-generator head
   (See et al., 2017) on top of the decoder,
   `P(w) = p_gen·softmax(W h)_w + (1−p_gen)·Σ_{j: x_j=w} a_j`, so unseen entity names
   can be copied from the source instead of being generated from memory.
1b. **Entity-substitution augmentation** (`--augment 0.5 --val_aug`, `text2triples/augment.py`).
   Error analysis (`tools/error_analysis.py`) showed that on unseen test domains all models
   ignore the input: subject recall ≈ 0.02 and only 5% of predicted entities occur in the text
   (e.g. *"Olga Bondareva died on December 9, 1991."* → `Ariane_5 | maidenFlight | 1913-09-01`).
   Cause: only 3,210 distinct training entities, each seen ~65 times, so memorising them is
   easier than reading them. Each epoch, half of the training texts get an extra copy in which
   entities found verbatim in the text (74% of mentions) are replaced consistently in text and
   triples by another training entity, a random 1–3-word name built from training words, or a
   random number. A fixed entity-substituted copy of validation is scored too and checkpoints
   are selected on the mean of both validation F1s.
2. **Beam search vs greedy** (beam 3/5/8, GNMT length penalty α=0.6) — chosen on validation.
3. **Pre-LN residual blocks + stronger dropout** (`configs/prenorm.json`): Pre-LN gives
   well-behaved gradients at initialisation (Xiong et al., 2020) and the extra dropout fights
   over-fitting — WebNLG has only ~35k training texts, tiny for a 50M-parameter model trained
   from scratch.
