"""Group scored samples and score each group: triple count, domain, seen/unseen, overlap."""

import json
from itertools import combinations
from pathlib import Path

from triple_scorer import aggregate


def size_bucket(n_triples):
    """Number of gold triples in a text: '1', '2' or '3+'."""
    return str(n_triples) if n_triples < 3 else "3+"


def overlap_type(triples):
    """How the gold triples of one text share entities.

    EPO    two triples link the same entity pair (in either direction);
    SEO    triples share at least one entity, but no entity pair;
    normal no entity is shared (includes single-triple texts).
    """
    pairs = [frozenset((s, o)) for s, _, o in triples]
    if len(set(pairs)) < len(pairs):
        return "EPO"
    for (s1, _, o1), (s2, _, o2) in combinations(triples, 2):
        if {s1, o1} & {s2, o2}:
            return "SEO"
    return "normal"


def unseen_domains(stats_path, gold_rows):
    """Test domains that never occur in training (train domains from Task B's stats.json)."""
    train = json.loads(Path(stats_path).read_text(encoding="utf-8"))["train"]["domains"]
    return {row["domain"] for row in gold_rows} - set(train)


def group_scores(gold_rows, samples, key):
    """Aggregate metrics per group; `key(gold_row)` names the group. Groups sorted by name."""
    groups = {}
    for row, sample in zip(gold_rows, samples, strict=True):
        if row["id"] != sample["id"]:
            raise ValueError(f"gold and samples out of order at {row['id']}")
        groups.setdefault(key(row), []).append(sample)
    return {name: aggregate(groups[name]) for name in sorted(groups)}
