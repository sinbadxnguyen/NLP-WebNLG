# Part B. Supervised text-to-triples extraction

## Data and method
We reversed the English GEM WebNLG+ 2020 mapping. Training uses all 35,426 verbalizations.
Validation (1,667) and test (1,779) use the first verbalization per entry. After case folding and
whitespace normalization, eight distinct training texts also occur in validation. We retained
the official partitions. No normalized training text occurs in test.

We used Qwen/Qwen2.5-1.5B-Instruct at revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306. B0 applies greedy decoding without
adaptation. B1 learns source-order triples. B2 learns lexicographically sorted triples from the
same initialization. B3 decodes the B2 adapter with a JSON schema, limiting each inner array to
three strings. Generation stops at EOS or 384 new tokens. The parser validates the final output.

Both training runs used 4-bit NF4 with double quantization and rank-16 LoRA (alpha 32, dropout
0.05) on attention and MLP projections. We masked prompt and padding tokens and supervised the
answer including EOS. The LM head runs only at positions predicting the answer.
We chose a 1.5B instruction model to fit the parameter limit and allow two independent GPU workers.
We used the Qwen chat tokenizer, a 512-token limit, seed 42, 1 epoch(s),
fused AdamW, learning rate 0.0002, cosine decay and 5% warmup. The selected training run
used Tesla T4, maximum microbatch 8 (1536 padded tokens per pass), effective batch 16. Logged process time across experiments was
15.21 summed worker-hours. This excludes setup, probes, and processes interrupted before logging.
It includes loading time. When workers overlap it is not elapsed wall time or billed quota.
The model has 1,562,179,072 parameters including 18,464,768 trainable parameters.
One group per epoch can contain fewer than 16 examples. See breakdown.csv for results by domain and triple count.

System prompt: Extract all factual WebNLG triples from the text. Return only a JSON array of [subject, predicate, object] arrays of strings. Use WebNLG relation names and underscores in entity names. Do not explain or invent facts.

## Results
We selected each adapter by epoch-end validation micro F1. Among the supervised variants,
B2 had the highest validation micro F1 (ties favor the earlier variant).
Only this variant was evaluated on test. Exact string matches require all three fields.
Duplicates and triple order are ignored. Malformed answers count as empty predictions and
are recorded separately.

| Model | Split | precision | recall | micro_f1 | macro_f1 | exact_set | parse_error |
|---|---|---:|---:|---:|---:|---:|---:|
| B0 | validation | 0.0011 | 0.0002 | 0.0003 | 0.0001 | 0.0000 | 0.8428 |
| B1 | validation | 0.9158 | 0.9122 | 0.9140 | 0.9112 | 0.7816 | 0.0000 |
| B2 | validation | 0.9270 | 0.9234 | 0.9252 | 0.9225 | 0.7984 | 0.0012 |
| B3 | validation | 0.8856 | 0.8779 | 0.8817 | 0.8711 | 0.7427 | 0.0066 |
| B2 | test | 0.4498 | 0.4854 | 0.4669 | 0.4749 | 0.2906 | 0.0169 |

## Error analysis
Sorting changed validation micro F1 by +0.0112.
Constrained decoding changed the invalid-output rate by +0.0054.
The selected model missed 2902 gold triples and predicted 3348 unmatched triples
on test. Exact scoring can penalize differences in spelling, underscores and literal quoting.
These comparisons use one seed and do not establish statistical significance.

### exact (web_nlg_en-test-0)

Estádio Municipal Coaracy da Mata Fonseca is the name of the ground of Agremiação Sportiva Arapiraquense in Arapiraca. Agremiação Sportiva Arapiraquense, nicknamed "Alvinegro", lay in the Campeonato Brasileiro Série C league from Brazil.

Gold: `[["Estádio_Municipal_Coaracy_da_Mata_Fonseca", "location", "Arapiraca"], ["Agremiação_Sportiva_Arapiraquense", "league", "Campeonato_Brasileiro_Série_C"], ["Campeonato_Brasileiro_Série_C", "country", "Brazil"], ["Agremiação_Sportiva_Arapiraquense", "nickname", "\"''Alvinegro\""], ["Agremiação_Sportiva_Arapiraquense", "ground", "Estádio_Municipal_Coaracy_da_Mata_Fonseca"]]`

Output: `[["Agremiação_Sportiva_Arapiraquense", "ground", "Estádio_Municipal_Coaracy_da_Mata_Fonseca"], ["Agremiação_Sportiva_Arapiraquense", "league", "Campeonato_Brasileiro_Série_C"], ["Agremiação_Sportiva_Arapiraquense", "nickname", "\"''Alvinegro\""], ["Campeonato_Brasileiro_Série_C", "country", "Brazil"], ["Estádio_Municipal_Coaracy_da_Mata_Fonseca", "location", "Arapiraca"]]`

### partial (web_nlg_en-test-3)

185 centimetre tall Aleksandr Prudnikov played for the Otkrytiye Arena based FC Spartak, Moscow.

Gold: `[["Aleksandr_Prudnikov", "height", "185.0 (centimetres)"], ["FC_Spartak_Moscow", "ground", "Otkrytiye_Arena"], ["Aleksandr_Prudnikov", "club", "FC_Spartak_Moscow"]]`

Output: `[["Aleksandr_Prudnikov", "club", "FC_Spartak_Moscow"], ["Aleksandr_Prudnikov", "club", "Otkrytiye_Arena"], ["Aleksandr_Prudnikov", "height", "185.0 (centimetres)"]]`

### miss (web_nlg_en-test-5)

The album 1969: The Velvet Underground Live is preceded by the Velvet Underground album Squeeze, which was followed by The Quine Tapes.

Gold: `[["Bootleg_Series_Volume_1:_The_Quine_Tapes", "precededBy", "Squeeze_(The_Velvet_Underground_album)"], ["Squeeze_(The_Velvet_Underground_album)", "followedBy", "1969:_The_Velvet_Underground_Live"]]`

Output: `[["1969:_The_Velvet_Undertown_Live", "albumArtist", "Velvet_Undertown"], ["1969:_The_Velvet_Undertown_Live", "precededBy", "Squeeze_(band)"], ["Squeeze_(band)", "associatedBand/associatedMusicalArtist", "The_Quine_Tapes"]]`

### invalid (web_nlg_en-test-39)

Born in 1878, Harry Carey later grew up to write and star in the movie McVeagh of the South Seas.

Gold: `[["McVeagh_of_the_South_Seas", "starring", "Harry_Carey_(actor_born_1878)"], ["McVeagh_of_the_South_Seas", "writer", "Harry_Carey_(actor_born_1878)"]]`

Output: `[["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878"], ["Harry_Carey", "birthYear", "1878`

