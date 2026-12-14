from model_b import tokenizer, encode
from webnlg import DATA, load_split, write

tok = tokenizer()
stats = {}
for split in ("train", "validation"):
    rows = load_split(split)
    sizes = []
    answers = []
    for row in rows:
        for canonical in (False, True):
            encoded = encode(tok, row, canonical)
            sizes.append(len(encoded["input_ids"]))
            answers.append(sum(x != -100 for x in encoded["labels"]))
    stats[split] = dict(
        rows=len(rows),
        maximum=max(sizes),
        p95=sorted(sizes)[int(0.95 * len(sizes))],
        maximum_answer=max(answers),
    )
    print(split, stats[split])
write(DATA / "tokens.json", stats)
