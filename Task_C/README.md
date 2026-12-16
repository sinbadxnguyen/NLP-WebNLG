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

From this folder (Python 3.10+, no GPU needed, no third-party packages for scoring):

```bash
python score_models.py
```

Writes to `results/`:

| File | Content |
|---|---|
| `test_scores.json`, `test_scores.md` | overall metrics, input checksums, unseen-domain list |
| `comparison.md` | A vs B by triple count (1/2/3+), seen vs unseen domain, entity overlap, domain; error-type counts |
| `breakdown.csv` | every breakdown row (model, grouping, group, n, TP/FP/FN, metrics) |
| `error_examples.md` | same-ID A / B / gold examples: wrong relation, wrong entity, extra, missing, overlapping relations |

Score other files with `--gold PATH` and `--model NAME=PATH` (repeatable). Seen/unseen domains come from the train domains in `../Task_B/results/stats.json` (`--stats`).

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
| `score_models.py` | command line: score A and B, write all result files |
| `breakdown.py` | triple-count bucket, entity-overlap type, unseen domains, per-group scores |
| `error_analysis.py` | label wrong triples: wrong relation / wrong entity / extra / missing |
| `error_examples.py` | pick and render same-ID A / B / gold examples |
| `report_tables.py` | markdown and CSV tables |
| `tests/test_triple_scorer.py` | wrong relation, missing, reordered, duplicated, malformed, ID checks |
| `tests/test_breakdown.py`, `tests/test_error_analysis.py`, `tests/test_error_examples.py` | grouping, error labelling, example selection |
| `tests/test_reference_scores.py` | B2 = TP 2737 / FP 3348 / FN 2902 (Kaggle 46.69%); A = 25.14%; both models' breakdowns match their handovers |
