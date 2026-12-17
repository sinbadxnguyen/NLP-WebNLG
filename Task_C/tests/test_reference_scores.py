"""Reproduce the scores A and B reported on the real test set."""

from pathlib import Path

import pytest

from breakdown import group_scores, size_bucket, unseen_domains
from triple_scorer import aggregate, load_jsonl, score_samples

TASK_C = Path(__file__).resolve().parents[1]
REPO = TASK_C.parent
GOLD = TASK_C / "data" / "test.jsonl"
A_PRED = REPO / "Task_A" / "results" / "A_for_C_test.jsonl"
B_PRED = REPO / "Task_B" / "results" / "B_for_C.jsonl"
STATS = REPO / "Task_B" / "results" / "stats.json"


def score_file(path):
    return aggregate(score_samples(load_jsonl(GOLD), load_jsonl(path)))


def test_gold_has_1779_unique_ids():
    ids = [row["id"] for row in load_jsonl(GOLD)]
    assert len(ids) == len(set(ids)) == 1779


def test_b2_matches_kaggle_counts():
    m = score_file(B_PRED)
    assert (m["n"], m["tp"], m["fp"], m["fn"]) == (1779, 2737, 3348, 2902)
    assert m["micro_f1"] == pytest.approx(0.4669054930058001)
    assert m["macro_f1"] == pytest.approx(0.47492424663588184)
    assert m["exact_set"] == pytest.approx(0.2906127037661608)
    assert m["malformed_rate"] == pytest.approx(0.016863406408094434)


def breakdown_f1(path, key):
    gold = load_jsonl(GOLD)
    groups = group_scores(gold, score_samples(gold, load_jsonl(path)), key)
    return {name: round(m["micro_f1"], 4) for name, m in groups.items()}


def test_b2_breakdown_matches_b_handover():
    by_size = breakdown_f1(B_PRED, lambda row: size_bucket(len(row["triples"])))
    assert by_size == {"1": 0.4035, "2": 0.5038, "3+": 0.4665}
    assert breakdown_f1(B_PRED, lambda row: row["domain"])["Film"] == 0.2029


def test_a_breakdown_matches_a_handover():
    by_size = breakdown_f1(A_PRED, lambda row: size_bucket(len(row["triples"])))
    assert {k: round(v, 3) for k, v in by_size.items()} == {"1": 0.040, "2": 0.213, "3+": 0.278}
    unseen = unseen_domains(STATS, load_jsonl(GOLD))
    assert unseen == {"Film", "MusicalWork", "Scientist"}
    seen = breakdown_f1(A_PRED, lambda row: "unseen" if row["domain"] in unseen else "seen")
    assert (round(seen["seen"], 3), round(seen["unseen"], 3)) == (0.437, 0.006)


def test_a_matches_reported_micro_f1():
    m = score_file(A_PRED)
    assert m["n"] == 1779
    assert round(m["micro_f1"], 4) == 0.2514
    assert m["malformed"] == 15
