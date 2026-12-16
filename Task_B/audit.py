"""Encode each chat prompt once. Persist integers only in a temporary cache."""

import os
from pathlib import Path

from model_b import LIMIT, encode, prompt, tokenizer
from webnlg import DATA, dump, load_split, write

tok = tokenizer()
stats = {}
cache = Path(os.environ.get("B_CACHE", "/tmp/b4-cache"))
cache.mkdir(exist_ok=True, parents=True)
for split in ("train", "validation"):
    rows = load_split(split)
    sizes, answers = [], []
    with (cache / (split + ".jsonl")).open("w", encoding="utf8") as stream:
        for i, row in enumerate(rows):
            prefix = prompt(tok, row["text"])
            item = {"prefix": prefix, "id": row["id"]}
            for mode in ("B1", "B2"):
                triples = row["triples"] if mode == "B1" else sorted(row["triples"])
                answer = tok.encode(dump(triples), add_special_tokens=False) + [
                    tok.eos_token_id
                ]
                n = len(prefix) + len(answer)
                if n > LIMIT:
                    raise ValueError(row["id"])
                if i < 5:
                    ref = encode(tok, row, mode == "B2")
                    assert (
                        prefix + answer == ref["input_ids"]
                        and [-100] * len(prefix) + answer == ref["labels"]
                    )
                sizes.append(n)
                answers.append(len(answer))
                item[mode] = answer
            if split == "train":
                print(dump(item), file=stream)
    stats[split] = dict(
        rows=len(rows),
        maximum=max(sizes),
        p95=sorted(sizes)[int(0.95 * len(sizes))],
        maximum_answer=max(answers),
    )
    print(split, stats[split])
write(DATA / "tokens.json", stats)
