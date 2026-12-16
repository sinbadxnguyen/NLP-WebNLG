"""Reproduce the scores A and B reported on the real test set."""

from pathlib import Path

import pytest

from triple_scorer import aggregate, load_jsonl, score_samples

TASK_C = Path(__file__).resolve().parents[1]
REPO = TASK_C.parent
GOLD = TASK_C / "data" / "test.jsonl"
A_PRED = REPO / "Task_A" / "results" / "A_for_C_test.jsonl"
B_PRED = REPO / "Task_B" / "results" / "B_for_C.jsonl"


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


def test_a_matches_reported_micro_f1():
    m = score_file(A_PRED)
    assert m["n"] == 1779
    assert round(m["micro_f1"], 4) == 0.2514
    assert m["malformed"] == 15
