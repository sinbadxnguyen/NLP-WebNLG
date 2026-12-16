"""Tests for grouping scored samples (triple count, domain, seen/unseen, overlap)."""

import json

import pytest

from breakdown import group_scores, overlap_type, size_bucket, unseen_domains
from triple_scorer import score_samples


@pytest.mark.parametrize("n, bucket", [(1, "1"), (2, "2"), (3, "3+"), (7, "3+")])
def test_size_bucket(n, bucket):
    assert size_bucket(n) == bucket


def test_overlap_normal_when_no_entity_is_shared():
    assert overlap_type([["a", "p", "b"], ["c", "q", "d"]]) == "normal"


def test_overlap_normal_for_a_single_triple():
    assert overlap_type([["a", "p", "b"]]) == "normal"


def test_overlap_seo_when_triples_share_one_entity():
    assert overlap_type([["a", "p", "b"], ["a", "q", "c"]]) == "SEO"


def test_overlap_seo_when_object_of_one_is_subject_of_another():
    assert overlap_type([["a", "p", "b"], ["b", "q", "c"]]) == "SEO"


def test_overlap_epo_when_two_triples_share_the_entity_pair():
    assert overlap_type([["a", "p", "b"], ["b", "q", "a"], ["a", "r", "c"]]) == "EPO"


def test_unseen_domains_are_test_domains_missing_from_train(tmp_path):
    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps({"train": {"domains": {"Airport": 9, "City": 3}}}))
    gold = [{"domain": d} for d in ["Airport", "Film", "City", "Film", "Scientist"]]
    assert unseen_domains(stats, gold) == {"Film", "Scientist"}


def test_group_scores_aggregates_each_group_separately():
    t1, t2, t3 = ["a", "p", "b"], ["a", "q", "c"], ["d", "r", "e"]
    gold = [
        {"id": "0", "domain": "X", "triples": [t1]},
        {"id": "1", "domain": "Y", "triples": [t1, t2]},
        {"id": "2", "domain": "X", "triples": [t3]},
    ]
    preds = [
        {"id": "0", "raw_output": json.dumps([t1])},
        {"id": "1", "raw_output": json.dumps([t1])},
        {"id": "2", "raw_output": json.dumps([t1])},
    ]
    groups = group_scores(gold, score_samples(gold, preds), lambda row: row["domain"])
    assert list(groups) == ["X", "Y"]
    assert (groups["X"]["n"], groups["X"]["tp"], groups["X"]["fp"]) == (2, 1, 1)
    assert (groups["Y"]["n"], groups["Y"]["tp"], groups["Y"]["fn"]) == (1, 1, 1)
