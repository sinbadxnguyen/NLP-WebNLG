# Part C — Data, Shared Evaluation and Comparative Analysis (report draft)

*Draft for the group IEEE report: Section III and the Part C subsections of Sections V and VI.
Tables and figures are labelled C1, C2, … and Fig. C1; renumber them when merging with Parts A and B.
Every number comes from `Task_C/results/` and is reproduced by `python score_models.py` and
`python build_knowledge_graph.py` (see `Task_C/README.md`).*

---

## III. Data and Task

### III-A. Task definition

Text-to-triples extraction maps an English text to the set of facts it expresses, each a triple
(subject, predicate, object). Entities follow the DBpedia naming of WebNLG (underscores instead of
spaces, e.g. `Alan_Shepard`); literals keep their surface form, including quotes (e.g.
`"1923-11-18"`). The output of a text is a *set*: the order of triples does not matter and a
repeated triple counts once.

### III-B. Dataset

We use the English part of WebNLG+ 2020 in its GEM release [Gardent et al.; Castro Ferreira et
al.; GEM], licensed CC BY-NC 4.0. WebNLG is a data-to-text corpus; we reverse it, so the
verbalisation becomes the input and its triple set the target. Training uses every
verbalisation (35,426 texts); validation and test use the first verbalisation of each entry
(1,667 and 1,779 texts). After case folding and whitespace normalisation, eight training texts
also occur in validation and none occur in test. Table C1 summarises the splits.

**Table C1 — Dataset splits.**

| Split | Texts | Domains | Relations | 1 triple | 2 triples | ≥3 triples |
|---|---|---|---|---|---|---|
| Train | 35,426 | 16 | 372 | 7,686 | 6,948 | 20,792 |
| Validation | 1,667 | 16 | 290 | 403 | 313 | 951 |
| Test | 1,779 | 19 | 220 | 369 | 349 | 1,061 |

A text has 1 to 7 gold triples (test mean 3.17). The 1,779 test texts hold 5,639 gold triples
but only 770 distinct ones, because test entries describing the same entity reuse facts.

### III-C. Distribution shift between validation and test

The test set is much harder than validation, for three measurable reasons:

1. **Unseen domains.** Three test domains never occur in training: Film (264 texts),
   MusicalWork (290) and Scientist (259), together 813 texts or 45.7% of test.
2. **Unseen relations.** 39 of the 220 test relations never occur in training. They cover
   37.0% of the gold triples in the unseen domains but only 2.6% in the seen domains.
3. **Fact overlap.** 99.2% of validation triples also occur in training, against 36.6% of test
   triples (Part A). Validation scores therefore over-estimate generalisation, and every
   comparison in this report is made on test.

Gold triples of one text also share entities. Every multi-triple test text links at least two of
its triples through a common entity (*single-entity overlap*, SEO: 1,285 texts); 125 texts contain
two relations between the same entity pair (*entity-pair overlap*, EPO), e.g. a person who is
both `writer` and `producer` of a film. The remaining 369 texts have a single triple.

---

## V. Experiments and Results — shared evaluation (Part C)

### V-x. Evaluation protocol

**Systems compared.** Model A is the from-scratch Transformer `aug_uscore` (epoch 34, beam 3,
selected by validation micro-F1). Model B is Qwen2.5-1.5B-Instruct with LoRA, configuration B2
(sorted targets, greedy decoding, handover package V5). Each model provides one prediction file
with the raw text it generated for every test id.

**Alignment.** Predictions are joined to the gold file by id, never by position. Scoring stops
if any id is missing, unexpected or duplicated; both files contain exactly the 1,779 test ids.
The gold file's SHA-256 matches the checksum recorded when the data were prepared, and every
result file records the checksums of its inputs.

**Parsing.** Both outputs go through one shared parser. An output is well-formed if it is a JSON
list whose items are lists of three non-empty strings. Otherwise it is *malformed*: it counts as
an empty prediction and the text stays in the denominator, so a model cannot gain by skipping
hard inputs. On every row, the shared parser agrees with the predictions each team exported.

**Matching and metrics.** A predicted triple is correct only if subject, predicate and object all
equal a gold triple of the same text, character for character. Per text, predicted and gold
triples are sets. We report micro precision, recall and F1 over summed TP, FP and FN; macro F1
(mean of per-text F1 = 2TP / (|pred| + |gold|)); exact-set accuracy (share of texts whose
predicted set equals the gold set); and the malformed-output rate.

**Validation of the scorer.** Unit tests cover a wrong relation, a missing triple, reordered
triples, duplicated triples, malformed outputs and id mismatches. On the real files the scorer
reproduces B2's Kaggle counts exactly (TP 2,737, FP 3,348, FN 2,902; micro-F1 0.4669), A's
micro-F1 of 0.2514, and the per-group scores both teams reported.

### V-y. Overall comparison

**Table C2 — Test results, strict scoring (1,779 texts).**

| Model | Micro P | Micro R | Micro F1 | Macro F1 | Exact-set | Malformed |
|---|---|---|---|---|---|---|
| A (from scratch) | 0.254 | 0.249 | 0.251 | 0.218 | 0.058 | 0.8% (15) |
| B (Qwen + LoRA) | 0.450 | 0.485 | **0.467** | **0.475** | **0.291** | 1.7% (30) |

B nearly doubles A's micro-F1 and recovers the full triple set of five times as many texts
(29.1% vs 5.8%). B's higher recall than precision means it tends to over-generate; A is balanced
but low on both. Both models rarely produce malformed output.

### V-z. Breakdowns

**Table C3 — Test results by group (P / R / F1).**

| Group | n | A P | A R | A F1 | B P | B R | B F1 |
|---|---|---|---|---|---|---|---|
| 1 triple | 369 | 0.036 | 0.046 | 0.040 | 0.377 | 0.434 | 0.404 |
| 2 triples | 349 | 0.196 | 0.234 | 0.213 | 0.481 | 0.529 | 0.504 |
| ≥3 triples | 1,061 | 0.290 | 0.267 | 0.278 | 0.451 | 0.483 | 0.467 |
| Seen domains | 966 | 0.458 | 0.417 | 0.437 | 0.681 | 0.681 | 0.681 |
| Unseen domains | 813 | 0.006 | 0.006 | 0.006 | 0.171 | 0.203 | 0.186 |
| EPO texts | 125 | 0.070 | 0.056 | 0.063 | 0.184 | 0.190 | 0.187 |
| SEO texts | 1,285 | 0.295 | 0.288 | 0.291 | 0.487 | 0.525 | 0.505 |

**Domain shift dominates.** On seen domains A reaches 0.437 and B 0.681. On the three unseen
domains A collapses to 0.006 while B keeps 0.186, about a quarter of its seen-domain score. The
pretrained model can copy unfamiliar names from the text; the model trained from scratch
mostly cannot (Section VI).

**Triple count.** A is weakest on single-triple texts (0.040). 65.3% of them come from unseen
domains, against about 40% of the longer texts, and with one triple a single wrong entity loses
the whole text. B's score
varies far less with text length (0.404–0.504).

**Overlap.** Texts with two relations on one entity pair (EPO) are the hardest group for both
models (A 0.063, B 0.187): the model must emit both relations, and missing either one costs
recall.

**Table C4 — Micro-F1 by domain (\* = unseen in training).**

| Domain | n | A | B | Domain | n | A | B |
|---|---|---|---|---|---|---|---|
| Airport | 95 | 0.297 | 0.754 | Food | 46 | 0.630 | 0.946 |
| Artist | 109 | 0.204 | 0.309 | MeanOfTransportation | 58 | 0.394 | 0.545 |
| Astronaut | 82 | 0.576 | 0.845 | Monument | 46 | 0.840 | 0.893 |
| Athlete | 50 | 0.396 | 0.567 | MusicalWork\* | 290 | 0.004 | 0.040 |
| Building | 46 | 0.647 | 0.668 | Politician | 29 | 0.667 | 0.858 |
| CelestialBody | 49 | 0.000 | 0.626 | Scientist\* | 259 | 0.014 | 0.359 |
| City | 83 | 0.000 | 0.352 | SportsTeam | 44 | 0.674 | 0.866 |
| ComicsCharacter | 30 | 0.746 | 0.915 | University | 90 | 0.410 | 0.664 |
| Company | 66 | 0.767 | 0.898 | WrittenWork | 43 | 0.094 | 0.300 |
| Film\* | 264 | 0.001 | 0.203 | | | | |

B has the higher F1 in all 19 domains. A comes closest on Building (0.647 vs 0.668) and Monument
(0.840 vs 0.893), where its precision is actually higher than B's (0.761 vs 0.670 and 0.902 vs
0.895). A scores zero on two *seen* domains, City and CelestialBody: the domain occurs in
training, but the test entities do not (Section VI-A). MusicalWork is B's hardest domain (0.040); A is near zero on all three
unseen domains.

---

## VI. Discussion and Error Analysis — comparative (Part C)

### VI-A. Error types

We label every wrong triple of a text by pairing predictions that are not gold (false positives)
with gold triples that were missed (false negatives):

- **wrong relation** — same subject and object, different predicate;
- **wrong entity** — same predicate, one entity different (or subject and object swapped);
- **extra** — a predicted triple with no such gold partner (hallucinated);
- **missing** — a gold triple with no such predicted partner.

Wrong-relation pairs are matched first; each gold triple is paired at most once. A paired error
is one false positive and one false negative.

**Table C5 — Error types on test (triple counts).**

| Model | Split | Wrong relation | Wrong entity | Extra | Missing | Malformed texts |
|---|---|---|---|---|---|---|
| A | all | 20 | 134 | 3,959 | 4,083 | 15 |
| A | seen | 19 | 68 | 1,553 | 1,852 | 3 |
| A | unseen | 1 | 66 | 2,406 | 2,231 | 12 |
| B | all | 419 | 1,005 | 1,924 | 1,478 | 30 |
| B | seen | 192 | 470 | 401 | 398 | 8 |
| B | unseen | 227 | 535 | 1,523 | 1,080 | 22 |

The two models fail in different ways. Only 3.7% of A's false positives are near misses (wrong
relation or entity); the rest are triples about entities that do not appear in the text. A has
learned the output format and the relation vocabulary, but it fills entity slots with names it
memorised in training instead of copying them from the input. On City texts, for instance, it
writes `Coden_Ayampenyet` for `Ciudad_Ayala`. For B, 42.5% of false positives are near misses
(62.3% on seen domains): it finds the right fact but names the relation or entity differently
from the gold annotation, e.g. `genre` for `literaryGenre`, `Cities` for `City`, `"UTC +8"` for
`+8`. From seen to unseen domains B's extra triples rise from 401 to 1,523, as it guesses facts and
relation names it has not seen.

### VI-B. Examples

**Table C6 — Same-id predictions of A and B (✓ correct, ✗ wrong).**

| Text (test id, domain) | Gold | A | B |
|---|---|---|---|
| *Max Benedict died in London.* (1404, Film\*) | (Max_Benedict, deathPlace, London) | ✗ (Max_Huiberts, deathPlace, London) — wrong entity | ✓ |
| *The Hobbit's genre is high fantasy.* (1738, WrittenWork) | (The_Hobbit, literaryGenre, High_fantasy) | ✗ (Hot, birthPlace, Hot) — extra | ✗ (The_Hobbit, genre, High_fantasy) — wrong relation |
| *Zaoyang time zone is UTC +8.* (1485, Astronaut) | (Zaoyang, utcOffset, +8) | ✗ (Staten_Island, utcOffset, "-8") — extra | ✗ (Zaoyang, utcOffset, "UTC +8") — wrong entity |
| *The University of Burgundy is located in Dijon.* (1288, University) | (University_of_Burgundy, campus, Dijon); (…, city, Dijon) | ✗ both missed | ✓ city; ✗ campus missed |
| *Anatole de Grunwald is the writer and producer of 'English Without Tears'.* (1748, Film\*) | (English_Without_Tears, producer, Anatole_de_Grunwald); (…, writer, …) | ✗ both missed | ✓ both |

The first row shows A's typical failure: the relation and object are right, but the subject is a
memorised name that begins like the real one. The Burgundy row shows the EPO difficulty: a single
phrase ("is located in") supports two gold relations, and B emits only one. The Hobbit and
Zaoyang rows show that strict exact matching also counts annotation-convention differences as
errors. All ten selected examples are listed in `results/error_examples.md`.

### VI-C. Knowledge graph of the predictions

We merge the triples predicted by both models over all test texts into one directed graph. Each
distinct triple becomes an edge from subject to object, labelled with the predicate. When the same
edge comes from several texts or from both models, the merged edge keeps every model name and
every source text id. It is also marked correct if it is a gold triple of at least one of its
source texts. The full edge list is `results/knowledge_graph/edges.csv`.

**Table C7 — Edges of the merged graph by source model.**

| Predicted by | Correct | Wrong | Total | Precision |
|---|---|---|---|---|
| Both A and B | 248 | 8 | 256 | 0.969 |
| A only | 10 | 3,148 | 3,158 | 0.003 |
| B only | 238 | 2,013 | 2,251 | 0.106 |
| All | 496 | 5,169 | 5,665 | 0.088 |

The graph has 5,665 distinct edges, of which 496 are correct, covering 64.4% of the 770 distinct
gold test triples. **Agreement between the two models is a strong signal of correctness:** 96.9%
of the edges both models predict are correct, against 0.3% of A-only and 10.6% of B-only edges.
Nearly every correct A edge is also found by B, so A adds almost no correct facts of its own.

Fig. C1 shows the neighbourhood of `Adolfo_Suárez_Madrid–Barajas_Airport`. It was chosen
automatically as the entity whose neighbourhood (8–16 edges) shows the widest mix of edge kinds.
The agreed edges (blue) are correct: location, elevation, runway names and lengths, operator.
A's own edges include invented facts, such as the airport located in Ícolo e Bengo (in Angola)
and a runway named "Am. J. Math.". B's only wrong edge is a near miss: operator `Enaire` where
the gold triple has `ENAIRE`.

**Fig. C1** — `figures/knowledge_graph_Adolfo_Suarez_Madrid_Barajas_Airport.png`. Colour shows
which model predicted the edge (blue both, orange A only, green B only); solid edges are gold
triples, dashed edges are wrong.

### VI-D. Limitations of the evaluation

- **Strict matching.** Exact string matching penalises surface variants of a correct fact
  (`Cities`/`City`, `Enaire`/`ENAIRE`, `"UTC +8"`/`+8`). B is hit hardest, since 42.5% of its
  false positives are such near misses; a normalised or partial-match metric would narrow the
  gap between the models' reported and actual quality.
- **One run each.** Each model is evaluated from a single training seed and one decoding setup,
  so small differences (e.g. per-domain scores on 29–50 texts) are not statistically
  established.
- **Error taxonomy.** Labels come from a greedy pairing rule. A triple with two wrong fields is
  counted as extra plus missing, not as a near miss.

### Key points for the conclusion (Section VII)

- The fine-tuned 1.5B pretrained model beats the from-scratch Transformer in every domain and
  group (test micro-F1 0.467 vs 0.251).
- The main difficulty is generalisation to unseen domains and unseen entities. A drops to almost
  zero there; B keeps 0.186.
- A's errors are hallucinated entities; B's are mostly near misses that strict matching counts
  as wrong.
- When both models predict the same triple, it is correct 97% of the time.
