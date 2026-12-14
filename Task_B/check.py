"""Fast regression checks for the data and scoring contract."""

from webnlg import load_split, dump, score, parse

rows = load_split("validation")
assert len(rows) == 1667 and len(set(r["id"] for r in rows)) == len(rows)
sample = next(r for r in rows if len(r["triples"]) == 2)
a, b = sample["triples"]


def metrics(raw):
    return score([sample], [dict(id=sample["id"], raw_output=raw)])


assert metrics(dump([b, a, a]))["micro_f1"] == 1
assert metrics(dump([a]))["recall"] == 0.5
assert metrics(dump([[a[0], "wrong", a[2]]]))["tp"] == 0
assert metrics("bad")["parse_error"] == 1
assert parse("[]") == [] and parse('[["a","b"]]') is None
try:
    score([sample], [])
except ValueError:
    pass
else:
    raise AssertionError("Missing prediction accepted")
print("Full-triple scorer OK")
