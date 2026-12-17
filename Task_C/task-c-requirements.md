# Task C — Requirements & Handover Facts

Source of truth: `Task_C_Viec_con_lai.docx` (C's remaining work) and `TaskA_ban_giao_C.docx` (A → C handover), plus `B_for_C_V5_Full/README_VI.txt` (B → C handover). This file restates them so they don't get lost. If a docx changes, update this file.

**Language:** everything in `Task_C/` is written in English: code, comments, docstrings, README, result tables and report text.

Project: Text-to-Triples on WebNLG+ 2020 (English). A = Transformer encoder–decoder from scratch. B = Qwen2.5-1.5B-Instruct + LoRA (config B2). C = shared evaluation, comparison, error analysis, knowledge graph, final report.

## 1. Inputs

| File | Where | Rows | Fields |
|---|---|---|---|
| Gold test | `Task_C/data/test.jsonl` (copied from `../B_for_C_V5_Full/test.jsonl`, SHA-256 matches B's `stats.json`) | 1,779 | `id, webnlg_id, domain, text, triples` |
| A predictions | `Task_A/results/A_for_C_test.jsonl` | 1,779 | `id, raw_output, predictions, model_output` |
| B predictions | `Task_B/results/B_for_C.jsonl` (identical to `../B_for_C_V5_Full/B_for_C.jsonl`) | 1,779 | `id, raw_output, predictions, parse_ok` |
| B reference metrics | `../B_for_C_V5_Full/B2/test_metrics.json` | — | TP 2737, FP 3348, FN 2902 |
| B test errors | `../B_for_C_V5_Full/B2/test_errors.jsonl` | — | for error analysis |
| Gold validation | `../B_for_C_V5_Full/validation.jsonl` | 1,667 | not needed for the A-vs-B test comparison |
| Existing scorer | `Task_B/webnlg.py` → `parse()`, `score()` | — | A already re-scored with this: Micro F1 0.2514 |

Gotchas found when reading the files:
- A's file has **no `parse_ok`** (B has it); A says malformed rows have empty `predictions`. A has 15 malformed rows (13 are empty strings from beam search).
- A's file has **no `text`** field → join to gold by `id`. B's README asks to also check input text and gold match when comparing with A; with A we can only check IDs (A says same order as gold).
- Domains in test: 19. Unseen in training: **Film (264), MusicalWork (290), Scientist (259) = 813 rows**; seen domains = 966 rows.

## 2. Scoring rules (must be identical for A and B)

1. Join each model's predictions to gold by `id`. Assert exactly 1,779 unique IDs, no missing/extra/duplicate, before scoring.
2. A triple is correct only if **subject, predicate and object all match exactly** (verbatim string match).
3. Per text: convert predictions and gold to **sets** (drop duplicate triples, ignore order between triples).
4. Malformed output → prediction = **empty set**, the sample is **kept** (counts toward FN and denominators).
5. Micro: sum TP/FP/FN over the whole set, then `P = TP/(TP+FP)`, `R = TP/(TP+FN)`, `F1 = 2TP/(2TP+FP+FN)`.

## 3. Work items (checklist from the docx)

### 3.1 Score both models on the same test set
- [x] Join predictions with gold by id; verify 1,779 unique IDs before scoring.
- [x] Write the shared scorer following §2.
- [x] Unit tests: wrong relation, missing triple, reordered triples, duplicated triples, malformed output.
- [x] Sanity check: B2 Micro F1 must reproduce Kaggle **46.69%** (TP 2737 / FP 3348 / FN 2902). A should reproduce **25.14%**. Both reproduced (`tests/test_reference_scores.py`).

### 3.2 Comparison & error analysis
- [x] A vs B table: Micro P, Micro R, Micro F1, per-text Macro F1, exact-set accuracy (whole triple set correct), malformed-output rate.
- [x] Breakdown by gold triple count per text: **1, 2, ≥3**.
- [x] Breakdown by domain; compare **seen vs unseen** domains.
- [x] Pick several same-ID sentences, show A / B / gold side by side. Cover: wrong entity, wrong relation, extra triples, missing triples, overlapping relations.

### 3.3 Knowledge graph
- [x] Merge predicted triples across texts. Edge = subject → object, labelled with the relation.
- [x] When merging duplicate edges, keep the **model name(s)** and **all source IDs**.
- [x] Export the edge list; pick a small readable subgraph to illustrate in the report.

### 3.4 Code & report
- [ ] Push to `Task_C/` on GitHub: scorer, tests, graph code, result tables, run instructions. State the data version (B_for_C **V5**) and the A/B configs scored (A = `aug_uscore` beam 3, epoch 34; B = **B2**).
- [ ] Write report sections: data, scoring criteria, comparison, error analysis. *Draft done: `report/partC_report.md` (Section III, Part C of V and VI).* Merge with A/B drafts, loss plots, improvement tables, KG figure.
- [ ] Team review of the **English PDF, IEEE template, all 7 sections, ≥ 6 pages**. GitHub link at the end; check repo access before submitting.

## 4. Known numbers to reproduce / cite

| | Micro P | Micro R | Micro F1 | Macro F1 | Exact-set | Malformed |
|---|---|---|---|---|---|---|
| A test (aug_uscore, b3) | 0.254 | 0.249 | 0.2514 | 0.218 | 0.059 | 0.8% (15) |
| B2 test | 0.4498 | 0.4854 | 0.4669 | 0.4749 | 0.2906 | 1.69% |

A extras: seen domains F1 0.437 / unseen 0.006; by triple count 1/2/≥3 (369/349/1,061 rows) = 0.040/0.213/0.278. Validation is inflated (99.2% of validation triples appear in train vs 36.6% for test), so compare on test only.

## 5. Materials for the report (already produced by A/B)

- A: `Task_A/figures/architecture.png`, `Task_A/figures/loss_all.png`, `Task_A/report/partA_report.md`, `Task_A/results/A_model_info.md`, results summary/examples. Checkpoint: Kaggle dataset `yonko2503/nlp-text2triples-task-a-checkpoint`.
- B: `../B_for_C_V5_Full/part_B.md`, `comparison.png`, `B1/loss.png`, `B2/loss.png`, `metrics.csv`, `breakdown.csv`, `selection.json`, `examples.jsonl`.
- Dataset credit: GEM WebNLG+ 2020 English (huggingface.co/datasets/GEM/web_nlg), CC BY-NC 4.0.

## 6. Findings so far (from `results/comparison.md`)

- B beats A in every group and every domain; the closest gap is Building (A 64.66 vs B 66.83). Overall micro F1: A 25.14, B 46.69.
- Seen vs unseen domains: A 43.68 / 0.58, B 68.11 / 18.55. A barely transfers to Film, MusicalWork, Scientist; B keeps about a quarter (27%) of its seen-domain score.
- A scores 0 on two **seen** domains (City, CelestialBody): it invents entity names (e.g. `Coden_Ayampenyet` for `Ciudad_Ayala`). Seen domain does not mean seen entities.
- Single-triple texts are hardest for A (F1 4.0) but not for B (40.4).
- Every multi-triple test text shares an entity, so overlap "normal" = single-triple texts. EPO texts (two relations on one entity pair, n=125) are hardest for both: A 6.26, B 18.73.
- Error types: A's wrong triples are mostly unpaired extra/missing (hallucinated entities; only 20 wrong-relation, 134 wrong-entity). B makes many near-misses: 419 wrong-relation (e.g. `genre` vs `literaryGenre`) and 1,005 wrong-entity (e.g. `Cities` vs `City`).
- Knowledge graph (`results/knowledge_graph/summary.md`): 5,665 distinct predicted edges, 496 correct. Both models agree on 256 edges, 248 of them correct (97%). A-only edges: 10 correct of 3,158; B-only: 238 of 2,251. Agreement between the two models is a strong signal of correctness.
- Figure `figures/knowledge_graph_Adolfo_Suarez_Madrid_Barajas_Airport.png`: A invents facts (location "Ícolo e Bengo", runway "Am. J. Math."), B makes near-misses (operator "Enaire" vs gold "ENAIRE").

