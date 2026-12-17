"""Shared strict scorer for Text-to-Triples predictions (Task C).

Rules (identical for model A and model B):
  * predictions are joined to gold by `id`; the ID sets must match exactly;
  * a triple is correct only if subject, predicate and object all match verbatim;
  * per text, triples form a set: duplicates are dropped, order is ignored;
  * `raw_output` is parsed by one shared parser; a malformed output counts as an
    empty prediction and the sample is still scored;
  * micro P/R/F1 sum TP/FP/FN over all texts; macro F1 averages per-text F1.
"""

import json
from collections import Counter
from pathlib import Path


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def parse_triples(raw):
    """Return a list of [subject, predicate, object] lists, or None if malformed."""
    try:
        triples = json.loads(raw)
    except (TypeError, ValueError, RecursionError):
        return None
    if not isinstance(triples, list):
        return None
    for triple in triples:
        if not (
            isinstance(triple, list)
            and len(triple) == 3
            and all(isinstance(x, str) and x.strip() for x in triple)
        ):
            return None
    return triples


def _duplicates(ids):
    return sorted(i for i, n in Counter(ids).items() if n > 1)


def join_by_id(gold_rows, pred_rows):
    """Pair each gold row with its prediction, in gold order. Raise on any ID mismatch."""
    gold_ids = [row["id"] for row in gold_rows]
    pred_ids = [row["id"] for row in pred_rows]
    problems = []
    if dup := _duplicates(gold_ids):
        problems.append(f"duplicate gold ids: {dup[:5]}")
    if dup := _duplicates(pred_ids):
        problems.append(f"duplicate prediction ids: {dup[:5]}")
    if missing := sorted(set(gold_ids) - set(pred_ids)):
        problems.append(f"{len(missing)} missing prediction ids: {missing[:5]}")
    if extra := sorted(set(pred_ids) - set(gold_ids)):
        problems.append(f"{len(extra)} unexpected prediction ids: {extra[:5]}")
    if problems:
        raise ValueError("; ".join(problems))
    by_id = {row["id"]: row for row in pred_rows}
    return [(row, by_id[row["id"]]) for row in gold_rows]


def score_samples(gold_rows, pred_rows):
    """Score every text; returns one dict per gold row (in gold order)."""
    samples = []
    for gold, pred in join_by_id(gold_rows, pred_rows):
        triples = parse_triples(pred["raw_output"])
        predicted = {tuple(t) for t in triples or []}
        expected = {tuple(t) for t in gold["triples"]}
        tp = len(predicted & expected)
        samples.append(
            dict(
                id=gold["id"],
                domain=gold.get("domain"),
                n_gold=len(expected),
                n_pred=len(predicted),
                tp=tp,
                fp=len(predicted) - tp,
                fn=len(expected) - tp,
                exact=predicted == expected,
                malformed=triples is None,
                missing=sorted(expected - predicted),
                extra=sorted(predicted - expected),
            )
        )
    return samples


def _f1(tp, n_pred, n_gold):
    return 1.0 if n_pred + n_gold == 0 else 2 * tp / (n_pred + n_gold)


def aggregate(samples):
    """Micro/macro metrics over a list of scored samples (any subset works)."""
    n = len(samples)
    if n == 0:
        raise ValueError("cannot aggregate zero samples")
    tp = sum(s["tp"] for s in samples)
    fp = sum(s["fp"] for s in samples)
    fn = sum(s["fn"] for s in samples)
    malformed = sum(s["malformed"] for s in samples)
    return dict(
        n=n,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=tp / (tp + fn) if tp + fn else 0.0,
        micro_f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        macro_f1=sum(_f1(s["tp"], s["n_pred"], s["n_gold"]) for s in samples) / n,
        exact_set=sum(s["exact"] for s in samples) / n,
        malformed=malformed,
        malformed_rate=malformed / n,
    )
