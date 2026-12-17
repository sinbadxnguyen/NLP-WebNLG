"""Label the wrong triples of each text.

A wrong predicted triple is paired with at most one missed gold triple:
  wrong_relation  same subject and object, different predicate;
  wrong_entity    same predicate, one entity changed (or subject/object swapped);
  extra           predicted triple with no such gold partner (hallucinated);
  missing         gold triple with no such predicted partner.
Wrong-relation pairs are matched first, then wrong-entity pairs.
"""

ERROR_TYPES = ("wrong_relation", "wrong_entity", "extra", "missing")


def _same_entities_other_relation(gold, pred):
    return gold[0] == pred[0] and gold[2] == pred[2] and gold[1] != pred[1]


def _same_relation_other_entity(gold, pred):
    if gold[1] != pred[1]:
        return False
    one_changed = (gold[0] == pred[0]) != (gold[2] == pred[2])
    swapped = gold[0] == pred[2] and gold[2] == pred[0]
    return one_changed or swapped


def _pair(missing, extra, match):
    pairs = []
    for pred in list(extra):
        gold = next((g for g in missing if match(g, pred)), None)
        if gold is not None:
            pairs.append((gold, pred))
            missing.remove(gold)
            extra.remove(pred)
    return pairs


def classify_errors(missing, extra):
    """Split one text's missed gold triples and extra predictions into error types."""
    missing = [tuple(t) for t in missing]
    extra = [tuple(t) for t in extra]
    wrong_relation = _pair(missing, extra, _same_entities_other_relation)
    wrong_entity = _pair(missing, extra, _same_relation_other_entity)
    return dict(
        wrong_relation=wrong_relation,
        wrong_entity=wrong_entity,
        extra=extra,
        missing=missing,
    )


def count_error_types(samples):
    """Total error counts over samples, plus the number of malformed texts."""
    counts = dict.fromkeys(ERROR_TYPES, 0)
    for sample in samples:
        for kind, items in classify_errors(sample["missing"], sample["extra"]).items():
            counts[kind] += len(items)
    counts["malformed_texts"] = sum(s["malformed"] for s in samples)
    return counts
