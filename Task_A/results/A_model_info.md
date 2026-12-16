# Task A — final model (sent to C with `A_for_C_test.jsonl`)

| item | value |
|---|---|
| configuration | `aug_uscore`: Transformer-base from scratch + `<U>` entity format + entity-substitution augmentation |
| selection rule | best micro-F1 on the original validation set over 5 runs × beam {1, 3, 5} (group rule) |
| decoding | beam search, **beam size 3**, length penalty α = 0.6, max 256 tokens |
| checkpoint | `best.pt` of epoch **34** (of 40), 50,869,056 parameters |
| validation micro-F1 | **0.8465** (P 0.877 / R 0.818), 1,667 texts |
| test micro-F1 | **0.2514** (P 0.254 / R 0.249), macro-F1 0.218, exact-set 0.059, malformed 0.8% (15 texts) |
| test by domain | seen domains 0.437 (966 texts) · unseen Film / MusicalWork / Scientist 0.006 (813 texts) |
| test by #triples | 1: 0.040 (369) · 2: 0.213 (349) · ≥3: 0.278 (1,061) |
| training | 1 h 59 min on one Tesla T4 (Kaggle), fp16, seed 42 |
| special token ids | `<pad>` 0, `<bos>` 1, `<eos>` 2, `<unk>` 3, `<S>` 4, `<P>` 5, `<O>` 6, `<U>` 7 |

`A_for_C_test.jsonl`: 1,779 lines, one per test ID (`web_nlg_en-test-0` … `-1778`, same order as
the gold file), no duplicates. Fields: `id`, `raw_output` (JSON array of triples, or the original
string when the output is malformed), `predictions` (list of `[subject, predicate, object]`, `[]`
for the 15 malformed outputs, which are kept), `model_output` (the decoder string). All scores
use the strict group rule (malformed = empty prediction) and were checked against
`Task_B/webnlg.py score()`.

Runner-up: `aug_copy` beam 5 (validation 0.822) is best on the entity-substituted validation set
(0.222 vs 0.101) but lower on the original validation set, so it is not the final model.
