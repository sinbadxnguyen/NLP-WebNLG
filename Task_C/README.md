# Task C · Evaluation and comparison

Shared, strict scoring of model A (Transformer from scratch, `aug_uscore`, beam 3) and model B (Qwen2.5-1.5B + LoRA, config B2) on the WebNLG+ 2020 English test set (1,779 texts).

Requirements and handover details: [task-c-requirements.md](task-c-requirements.md).

## Scoring rules

- Predictions are joined to gold by `id`; the run stops if any ID is missing, unexpected or duplicated.
- A triple is correct only if subject, predicate and object all match verbatim.
- Per text, triples form a set: duplicates are dropped and order is ignored.
- Each model's `raw_output` is parsed by the same parser. Malformed output counts as an empty prediction; the text is still scored.
- Micro P/R/F1 sum TP/FP/FN over all texts. Macro F1 is the mean per-text F1. Exact-set is the share of texts whose predicted set equals the gold set.

## Data

| File | Source | SHA-256 |
|---|---|---|
| `data/test.jsonl` | gold, from B's package `B_for_C_V5_Full` (GEM WebNLG+ 2020, first verbalisation per entry) | `a42d08d1…` |
| `../Task_A/results/A_for_C_test.jsonl` | A predictions | `b82196d9…` |
| `../Task_B/results/B_for_C.jsonl` | B2 predictions (V5) | `9b17dee4…` |

Full checksums are written to `results/test_scores.json` on every run.

## Run

From this folder (Python 3.9+, no GPU needed, no third-party packages for scoring):

```bash
python score_models.py
```

Writes `results/test_scores.json` and `results/test_scores.md`. Score other files with `--gold PATH` and `--model NAME=PATH` (repeatable).

Tests (unit cases plus a check that A and B reproduce their reported scores):

```bash
pip install -r requirements.txt
python -m pytest
```

## Results (test, strict)

| Model | Micro P | Micro R | Micro F1 | Macro F1 | Exact-set | Malformed |
|---|---|---|---|---|---|---|
| A | 25.42% | 24.86% | 25.14% | 21.76% | 5.85% | 0.84% |
| B | 44.98% | 48.54% | 46.69% | 47.49% | 29.06% | 1.69% |

## Files

| File | Purpose |
|---|---|
| `triple_scorer.py` | parse, join by ID, per-text scoring, micro/macro aggregation |
| `score_models.py` | command line: score A and B, write result tables |
| `tests/test_triple_scorer.py` | wrong relation, missing, reordered, duplicated, malformed, ID checks |
| `tests/test_reference_scores.py` | B2 = TP 2737 / FP 3348 / FN 2902 (Kaggle 46.69%); A = 25.14% |
