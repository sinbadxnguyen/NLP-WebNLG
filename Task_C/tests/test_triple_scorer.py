"""Unit tests for the shared Task C scorer (strict, exact full-triple match)."""

import json

import pytest

from triple_scorer import aggregate, join_by_id, parse_triples, score_samples

T1 = ["Alan_Shepard", "birthPlace", "New_Hampshire"]
T2 = ["Alan_Shepard", "deathPlace", "California"]
T3 = ["Alan_Shepard", "birthDate", '"1923-11-18"']


def gold(i, triples, domain="Astronaut"):
    return {"id": f"t-{i}", "domain": domain, "text": "...", "triples": triples}


def pred(i, triples=None, raw=None):
    return {"id": f"t-{i}", "raw_output": raw if raw is not None else json.dumps(triples)}


def score_one(gold_triples, raw_output):
    [sample] = score_samples([gold(0, gold_triples)], [pred(0, raw=raw_output)])
    return sample


# --- the five cases required by the task -------------------------------------


def test_wrong_relation_is_both_a_false_positive_and_a_false_negative():
    wrong = ["Alan_Shepard", "deathPlace", "New_Hampshire"]
    s = score_one([T1], json.dumps([wrong]))
    assert (s["tp"], s["fp"], s["fn"], s["exact"]) == (0, 1, 1, False)


def test_missing_triple_counts_as_false_negative_only():
    s = score_one([T1, T2], json.dumps([T1]))
    assert (s["tp"], s["fp"], s["fn"], s["exact"]) == (1, 0, 1, False)


def test_triple_order_is_ignored():
    s = score_one([T1, T2, T3], json.dumps([T3, T1, T2]))
    assert (s["tp"], s["fp"], s["fn"], s["exact"]) == (3, 0, 0, True)


def test_duplicated_predicted_triple_is_counted_once():
    s = score_one([T1, T2], json.dumps([T1, T1, T1, T2]))
    assert (s["tp"], s["fp"], s["fn"], s["exact"]) == (2, 0, 0, True)


def test_duplicated_gold_triple_is_counted_once():
    s = score_one([T1, T1], json.dumps([T1]))
    assert (s["n_gold"], s["tp"], s["fn"], s["exact"]) == (1, 1, 0, True)


@pytest.mark.parametrize(
    "raw",
    [
        "",  # empty string (A's beam-search failures)
        "not json",
        '[["a", "b"]]',  # wrong arity
        '[["a", "b", "c", "d"]]',
        '[["a", "b", 3]]',  # non-string field
        '[["a", " ", "c"]]',  # blank field
        '{"s": "a"}',  # not a list
        '[["a", "b", "c"], "x"]',  # one bad item spoils the whole output
    ],
)
def test_malformed_output_scores_as_empty_prediction_and_keeps_the_sample(raw):
    s = score_one([T1, T2], raw)
    assert s["malformed"] is True
    assert (s["n_pred"], s["tp"], s["fp"], s["fn"]) == (0, 0, 0, 2)


def test_valid_empty_list_is_not_malformed():
    s = score_one([T1], "[]")
    assert s["malformed"] is False
    assert (s["tp"], s["fn"]) == (0, 1)


def test_match_is_exact_with_no_normalisation():
    s = score_one([T1], json.dumps([["alan_shepard", "birthPlace", "New_Hampshire"]]))
    assert s["tp"] == 0


# --- parsing ------------------------------------------------------------------


def test_parse_returns_triples_for_well_formed_output():
    assert parse_triples(json.dumps([T1, T2])) == [T1, T2]


def test_parse_returns_none_for_non_string_input():
    assert parse_triples(None) is None


# --- ID checks ----------------------------------------------------------------


def test_join_pairs_rows_by_id_not_by_position():
    pairs = join_by_id([gold(0, [T1]), gold(1, [T2])], [pred(1, [T2]), pred(0, [T1])])
    assert [(g["id"], p["id"]) for g, p in pairs] == [("t-0", "t-0"), ("t-1", "t-1")]


@pytest.mark.parametrize(
    "preds, message",
    [
        ([pred(0, [T1])], "missing"),
        ([pred(0, [T1]), pred(1, [T2]), pred(2, [T3])], "unexpected"),
        ([pred(0, [T1]), pred(0, [T1]), pred(1, [T2])], "duplicate"),
    ],
)
def test_join_rejects_missing_extra_or_duplicate_ids(preds, message):
    with pytest.raises(ValueError, match=message):
        join_by_id([gold(0, [T1]), gold(1, [T2])], preds)


def test_join_rejects_duplicate_gold_ids():
    with pytest.raises(ValueError, match="duplicate"):
        join_by_id([gold(0, [T1]), gold(0, [T1])], [pred(0, [T1])])


# --- aggregation --------------------------------------------------------------


def test_aggregate_computes_micro_macro_exact_and_malformed_rate():
    golds = [gold(0, [T1, T2]), gold(1, [T1]), gold(2, [T3])]
    preds = [pred(0, [T1, T2]), pred(1, [T2]), pred(2, raw="")]
    m = aggregate(score_samples(golds, preds))
    assert (m["n"], m["tp"], m["fp"], m["fn"]) == (3, 2, 1, 2)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 4)
    assert m["micro_f1"] == pytest.approx(4 / 7)
    assert m["macro_f1"] == pytest.approx((1 + 0 + 0) / 3)
    assert m["exact_set"] == pytest.approx(1 / 3)
    assert (m["malformed"], m["malformed_rate"]) == (1, pytest.approx(1 / 3))


def test_aggregate_handles_no_predictions_at_all():
    m = aggregate(score_samples([gold(0, [T1])], [pred(0, raw="")]))
    assert (m["precision"], m["recall"], m["micro_f1"]) == (0.0, 0.0, 0.0)
