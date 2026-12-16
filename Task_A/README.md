# Task A — Transformer encoder–decoder from scratch for Text-to-Triples (WebNLG+ 2020)

Input: an English text. Output: the set of `(subject, predicate, object)` triples it expresses.
The whole architecture is hand-written in PyTorch following Vaswani et al. (2017):
`nn.Transformer*`, `nn.MultiheadAttention`, PyTorch's fused attention and `nn.LayerNorm` are
**not** used (`tests/sanity_check.py` checks it).

**Quick links:** results → [`results/summary.md`](results/summary.md) ·
report draft → [`report/partA_report.md`](report/partA_report.md) ·
block diagram → [`figures/architecture.png`](figures/architecture.png) ·
checkpoint → see [Checkpoint and demo](#checkpoint-and-demo)

## Layout

| path | what it does | task |
|---|---|---|
| `text2triples/data.py` | load WebNLG (HF `GEM/web_nlg` parquet, or JSONL via `--data_dir`), linearise / parse triples, `Dataset`, shift-by-one `collate`, length-bucketed sampler | A1, A2 |
| `text2triples/tokenizer.py` | byte-level BPE trained on the **train split only**; writes `special_tokens.json` | A1 |
| `text2triples/model.py` | embedding, sinusoidal positional encoding, scaled dot-product attention, multi-head self / masked / cross attention, FFN, residual + LayerNorm, encoder, decoder, tied output projection, padding & causal masks, optional copy head | A2, A3, A5 |
| `text2triples/decoding.py` | greedy and batched beam search (GNMT length penalty) | A3, A5 |
| `text2triples/train.py` | teacher forcing, label-smoothed cross-entropy, Adam + Noam warm-up, AMP, best checkpoint on validation, CSV logs, `run_info.json` | A4 |
| `text2triples/augment.py` | entity-substitution augmentation and the entity-substituted validation set | A5 |
| `text2triples/predict.py` | decode a split with several beam sizes; writes predictions, scores and the hand-off file for C | A4, A5 |
| `text2triples/metrics.py` | micro P/R/F1 (full triple), macro F1, exact-set accuracy, malformed-output rate, breakdown by #triples and domain; strict (group rule) and lenient | A4 |
| `text2triples/export.py` | hand-off format for C (same schema as Task B) | A5 |
| `text2triples/plot_loss.py` | loss / F1 curves | A6 |
| `demo.py` | load a checkpoint and extract triples from your own sentences | A6 |
| `tests/sanity_check.py` | 49 checks: masks, shift, parser, metrics, tokenizer, `<U>` format, copy head, overfit-4-examples, forbidden modules | A3, A4 |
| `tools/make_kaggle_notebook.py` | self-contained Kaggle training notebook (all sources embedded) + `kernel-metadata.json` | — |
| `tools/make_eval_notebook.py` | Kaggle notebook that re-decodes finished runs on the entity-substituted validation set | A5 |
| `tools/rescore.py` | re-scores every run (strict + lenient), writes the C files, cross-checks with Task B's scorer, builds `results/summary.*` | A5 |
| `tools/error_analysis.py` | seen vs unseen domains, entity/relation recall, malformed kinds, side-by-side examples | A6 |
| `tools/export_checkpoint.py` | inference-only copy of a run (weights + tokenizer + SHA256) for sharing | A6 |
| `tools/plot_architecture.py` | `figures/architecture.png` | A6 |
| `results/` | per-run logs, `run_info.json`, loss plot, metrics, test predictions, hand-off files; `summary.md` | A4–A6 |
| `report/partA_report.md` | report draft for the Transformer parts (English) | A6 |

## Data

WebNLG+ 2020 English, GEM release: 35,426 training texts (one per lexicalisation), 1,667
validation and 1,779 test texts (first reference of each entry). IDs (`web_nlg_en-<split>-<i>`),
texts and triples are **identical, line by line, to Task B's `webnlg.py`**, so C can score both
models on the same samples. The code downloads the data itself; `--data_dir` reads
`{train,validation,test}.jsonl` with fields `id, text, triples, category` instead.

## Output format

The decoder generates linearised triples, entity/relation strings verbatim from WebNLG:

```
<S> Aarhus_Airport <P> runwayLength <O> 2776.0 <S> Aarhus_Airport <P> elevationAboveTheSeaLevel_(in_metres) <O> 25.0
```

With `--split_underscore` every `_` inside a field is written as the token `<U>` (lossless).
`parse_triples` splits on `<S>/<P>/<O>`, removes duplicates and marks the output **malformed** if
there is text outside a triple, an empty field, or no triple at all.

### Hand-off file for C (`*_for_C.jsonl`, same schema as Task B's `B_for_C.jsonl`)

```json
{"id": "web_nlg_en-test-0", "raw_output": "[[\"s\", \"p\", \"o\"], ...]",
 "predictions": [["s", "p", "o"], ...], "model_output": "<S> s <P> p <O> o ..."}
```

`raw_output` is a JSON array for a well-formed output and the original string otherwise, so the
group's JSON parser reads exactly the triples Task A's parser reads, and a malformed output counts
as an empty prediction. `tools/rescore.py` checks, file by file, that `Task_B/webnlg.py score()`
gives the same micro P/R/F1, macro F1, exact-set and malformed rate as `text2triples/metrics.py`.

The file to use for the final comparison is **`results/A_for_C_test.jsonl`** (see Final model).

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126   # or /cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tests\sanity_check.py          # ~1 min on CPU, prints ALL 49 CHECKS PASSED
```

## Train and predict

On a GPU machine, from this folder:

```powershell
python -m text2triples.train --config configs/base.json --out runs/base                       # baseline
python -m text2triples.train --config configs/base.json --out runs/aug_uscore `
       --split_underscore --augment 0.5 --val_aug --eval_gen_start 6 --eval_gen_every 2        # improvement
python -m text2triples.predict --run runs/aug_uscore --split validation --beam_sizes 1,3,5
python -m text2triples.predict --run runs/aug_uscore --split validation_aug --beam_sizes 1,3,5
python -m text2triples.predict --run runs/aug_uscore --split test --beam_sizes 5
python -m text2triples.plot_loss runs/base runs/aug_uscore --out figures/loss.png
```

Every CLI option can also go in a JSON config (`configs/`); command-line values win. `--resume`
continues from `last.pt`.

### On Kaggle (how every result here was produced)

```powershell
pip install kaggle      # Kaggle API token in ~/.kaggle/access_token
python tools/make_kaggle_notebook.py --username <kaggle-user> --run aug_uscore `
       --extra "--split_underscore --augment 0.5 --val_aug --eval_gen_start 6 --eval_gen_every 2" `
       --slug nlp-text2triples-parta-aug-uscore --out kaggle/aug_uscore
kaggle kernels push -p kaggle/aug_uscore --accelerator NvidiaTeslaT4
kaggle kernels status <kaggle-user>/nlp-text2triples-parta-aug-uscore
kaggle kernels output <kaggle-user>/nlp-text2triples-parta-aug-uscore -p kaggle_results/aug_uscore
python tools/rescore.py      # strict scores, C files, summary tables
```

The notebook writes all source files, runs the sanity checks, trains, decodes validation and test
with beam 1/3/5 and plots the loss. A Kaggle account runs at most 2 GPU sessions at a time.

## Configuration (baseline = Transformer-base)

| item | value |
|---|---|
| layers | 6 encoder + 6 decoder, post-LN |
| d_model / heads / d_ff | 512 / 8 / 2048 |
| dropout, label smoothing | 0.1, 0.1 |
| embeddings | shared source / target / output (tied), scaled by √d_model |
| tokenizer | byte-level BPE trained on the train split only, 16k requested, min. frequency 2: 14,781 types (base) / 13,120 types (runs with `<U>`) |
| special ids | PAD 0, BOS 1, EOS 2, UNK 3, `<S>` 4, `<P>` 5, `<O>` 6, `<U>` 7 (runs with `--split_underscore`) |
| max source / target / generated length | 256 / 256 / 256 tokens (longest train source 85, target 159: no truncation) |
| optimiser | Adam β=(0.9, 0.98), ε=1e-9, Noam schedule, warm-up 4,000, grad clip 1.0 |
| batch | 64 texts, length-bucketed |
| selection | best validation micro-F1 (greedy); with `--val_aug` the mean of validation and entity-substituted validation F1; early stop after 8 evaluations without gain |
| seed / hardware | 42 / one Tesla T4 16 GB on Kaggle, PyTorch 2.11, CUDA 13.0 |

`results/<run>/run_info.json` records parameter count, hardware, AMP type, lengths, best epoch and
training time; `epoch_log.csv` / `train_log.csv` hold the loss curves.

## Results

Full tables (validation, entity-substituted validation, test, by #triples and domain):
[`results/summary.md`](results/summary.md). Strict scoring, test set:

| run | change | best val F1 (beam) | val-aug F1 (b5) | test F1 greedy | test F1 at chosen beam |
|---|---|---|---|---|---|
| base | Transformer-base | 0.775 (b3) | 0.034 | 0.227 | 0.228 |
| uscore | + `<U>` entity format | 0.791 (b3) | 0.037 | 0.234 | 0.247 |
| copy | + `<U>` + copy head | 0.784 (b5) | 0.038 | 0.224 | 0.240 |
| **aug_uscore** (final) | + `<U>` + entity augmentation | **0.8465 (b3)** | 0.103 | 0.242 | **0.251** |
| aug_copy | + `<U>` + copy + entity augmentation | 0.822 (b5) | 0.222 | 0.219 | 0.233 |

Training curves of all runs: [`figures/loss_all.png`](figures/loss_all.png).

Validation and test differ a lot: 99.2% of validation triples occur in the training set, against
36.6% of test triples, and 46% of test comes from three domains absent from training (Film,
MusicalWork, Scientist), where the baseline scores ~0 F1 because it reproduces memorised
training entities instead of reading names from the input. See `report/partA_report.md`, Sec. VI.

## Improvements tried (task A5)

1. **`<U>` entity format** (`--split_underscore`) — entity sub-words in the target become identical
   to those in the text.
2. **Copy mechanism** (`--copy`) — pointer-generator head (See et al., 2017):
   `P(w) = p_gen·P_vocab(w) + (1−p_gen)·Σ_{j: x_j=w} a_j`.
3. **Entity-substitution augmentation** (`--augment 0.5 --val_aug`) — entities found verbatim in a
   training text are replaced consistently in text and triples by new names, so they must be read
   from the input; checkpoints are selected on validation + entity-substituted validation.
4. **Beam search vs greedy** (beam 3 / 5) — compared on validation.

### Not run

- `configs/prenorm.json` (Pre-LN residual blocks, dropout 0.3): implemented and unit-tested, **not
  trained** (GPU budget: Kaggle allows 2 GPU sessions at a time, one run takes 1.2–3.5 h).
- Beam 8, other length penalties, a smaller model, several seeds: not tried; every number comes
  from one run with seed 42.

## Final model

**`aug_uscore`, beam 3, checkpoint of epoch 34** — chosen by the group rule: best micro-F1 on the
original validation set over 5 runs × beam {1, 3, 5}. Model card: [`results/A_model_info.md`](results/A_model_info.md).

| | texts | micro P | micro R | micro F1 | macro F1 | exact-set | malformed |
|---|---|---|---|---|---|---|---|
| validation | 1,667 | 0.877 | 0.818 | **0.8465** | 0.837 | 0.524 | 0.2% |
| test | 1,779 | 0.254 | 0.249 | **0.2514** | 0.218 | 0.059 | 0.8% |
| test, seen domains | 966 | | | 0.437 | | | |
| test, unseen domains (Film, MusicalWork, Scientist) | 813 | | | 0.006 | | | |
| test, 1 / 2 / ≥3 gold triples | 369 / 349 / 1,061 | | | 0.040 / 0.213 / 0.278 | | | |

Hand-off files: [`results/A_for_C_test.jsonl`](results/A_for_C_test.jsonl) (1,779 lines, one per
test ID, no duplicates, malformed outputs kept with `predictions: []`) and
`results/A_for_C_validation.jsonl`. Correct / wrong examples: [`results/examples.md`](results/examples.md).

## Checkpoint and demo

Download: **https://www.kaggle.com/datasets/yonko2503/nlp-text2triples-task-a-checkpoint**
(`best.pt` 194 MB with weights + model config + training args, `config.json`, `tokenizer/`,
`run_info.json`, `SHA256SUMS`; made with `tools/export_checkpoint.py`).

```powershell
pip install kaggle        # Kaggle API token in ~/.kaggle/access_token
kaggle datasets download yonko2503/nlp-text2triples-task-a-checkpoint -p checkpoints/aug_uscore --unzip
python demo.py "Alan Shepard was born in New Hampshire and died in California."
#   (Alan_Shepard | deathPlace | California)
#   (Alan_Shepard | birthPlace | New_Hampshire)
python demo.py --beam 1 --json --file my_texts.txt     # one text per line
```

`demo.py` uses `checkpoints/aug_uscore` and beam 3 by default (`--run`, `--beam` to change). Tested
by downloading the dataset into an empty folder: checksums match and the demo prints the triples above.
