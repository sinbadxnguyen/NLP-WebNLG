"""Hand-off format for member C (same schema as Task B's B_for_C.jsonl).

One JSON object per line, in test-set order:
    {"id": "web_nlg_en-test-0",
     "raw_output": "[[\"s\", \"p\", \"o\"], ...]",      # JSON array string, read by C's / B's parser
     "predictions": [["s", "p", "o"], ...],             # same triples as a list ([] if malformed)
     "model_output": "<S> s <P> p <O> o ..."}           # what the decoder actually produced

Part A's model emits the linearised <S>/<P>/<O> format, not JSON. A well-formed output is
converted to a JSON array so the group's JSON parser reads exactly the triples A's parser
reads; a malformed output keeps the original string, so the JSON parser also rejects it and
it counts as an empty prediction - the group's strict rule.
"""
from __future__ import annotations

import json


def to_c_record(rec: dict) -> dict:
    ok = rec.get("parse_ok", True)
    preds = [list(t) for t in rec["pred"]] if ok else []
    raw = json.dumps(preds, ensure_ascii=False) if ok else rec["raw_output"]
    return {"id": rec["id"], "raw_output": raw, "predictions": preds, "model_output": rec["raw_output"]}


def write_for_c(records: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(to_c_record(r), ensure_ascii=False) + "\n")
