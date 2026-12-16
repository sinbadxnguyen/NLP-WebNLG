"""WebNLG+ English, in GEM row order. No dependency on A or C."""

import hashlib
import json
import urllib.request
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

DATA = Path("data")
DIGESTS = {
    "train": "959646a986465c436362dfc44bb4966d5a2d39f2725b39fe32701981daf666d0",
    "val": "8214bf87ff0369e505ba5c11cdbbaa1127f7908ad77a75a2f1d1a76730c3a954",
    "test": "68a4a919a9b805e17959a52f7d5c14a6083bba1459645b4189824fca468e362d",
}
URL = "https://storage.googleapis.com/huggingface-nlp/datasets/gem/gem_web_nlg/"


def dump(obj):
    return json.dumps(obj, ensure_ascii=False)


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def save_lines(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf8", newline="\n") as stream:
        for row in rows:
            print(dump(row), file=stream)
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split(split):
    path = DATA / (split + ".jsonl")
    if digest(path) != read(DATA / "stats.json")[split]["sha256"]:
        raise ValueError("Data changed. Run prepare again.")
    return lines(path)


def convert(split, examples):
    index = 0
    for example in examples:
        triples = [[x.strip() for x in item.split("|")] for item in example["input"]]
        if not triples or any(len(t) != 3 or not all(t) for t in triples):
            raise ValueError(example["webnlg-id"])
        texts = example["target"] if split == "train" else example["target"][:1]
        if not texts or not all(t.strip() for t in texts):
            raise ValueError(example["webnlg-id"])
        for text in texts:
            yield dict(
                id=f"web_nlg_en-{split}-{index}",
                webnlg_id=example["webnlg-id"],
                domain=example["category"],
                text=text,
                triples=triples,
            )
            index += 1


def prepare():
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    stats, texts = {}, {}
    for suffix, expected in DIGESTS.items():
        split = "validation" if suffix == "val" else suffix
        path = DATA / "raw" / f"webnlg_en_{suffix}.json"
        if not path.exists():
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(
                        URL + path.name, timeout=180
                    ) as response:
                        content = response.read()
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError("Unexpected download: " + path.name)
            path.write_bytes(content)
        if digest(path) != expected:
            raise ValueError("Checksum mismatch: " + path.name)
        rows = list(convert(split, read(path)["values"]))
        output = DATA / (split + ".jsonl")
        save_lines(output, rows)
        texts[split] = {" ".join(r["text"].casefold().split()) for r in rows}
        stats[split] = dict(
            count=len(rows),
            sha256=digest(output),
            duplicate_texts=len(rows) - len(texts[split]),
            domains=Counter(r["domain"] for r in rows),
            sizes=Counter(len(r["triples"]) for r in rows),
            relations=Counter(t[1] for r in rows for t in r["triples"]),
        )
        print(split, len(rows), digest(output))
    stats["shared_texts"] = {
        a + "_" + b: len(texts[a] & texts[b]) for a, b in combinations(texts, 2)
    }
    write(DATA / "stats.json", stats)
    print(stats["shared_texts"])


def parse(raw):
    try:
        triples = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        return None
    if isinstance(triples, list) and all(
        isinstance(t, list)
        and len(t) == 3
        and all(isinstance(x, str) and x.strip() for x in t)
        for t in triples
    ):
        return triples
    return None


def score(rows, predictions, errors=None):
    by_id = {p["id"]: p["raw_output"] for p in predictions}
    if (
        len(by_id) != len(predictions)
        or set(by_id) != {r["id"] for r in rows}
        or not rows
    ):
        raise ValueError("Duplicate, missing or unexpected IDs")
    hit = pred = gold = exact = invalid = macro = 0
    for row in rows:
        raw = by_id[row["id"]]
        triples = parse(raw)
        a = set(map(tuple, triples or []))
        b = set(map(tuple, row["triples"]))
        matched = len(a & b)
        hit += matched
        pred += len(a)
        gold += len(b)
        invalid += triples is None
        exact += a == b
        macro += 2 * matched / (len(a) + len(b))
        if errors is not None and a != b:
            errors.append(
                dict(
                    id=row["id"],
                    text=row["text"],
                    raw_output=raw,
                    invalid=triples is None,
                    missing=sorted(b - a),
                    extra=sorted(a - b),
                )
            )
    return dict(
        n=len(rows),
        tp=hit,
        fp=pred - hit,
        fn=gold - hit,
        precision=hit / max(pred, 1),
        recall=hit / gold,
        micro_f1=2 * hit / (pred + gold),
        macro_f1=macro / len(rows),
        exact_set=exact / len(rows),
        parse_error=invalid / len(rows),
    )


if __name__ == "__main__":
    prepare()
