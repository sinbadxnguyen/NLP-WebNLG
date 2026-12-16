"""Tests for labelling wrong triples as relation / entity / extra / missing errors."""

from error_analysis import classify_errors, count_error_types

GOLD_1 = ("Cyril_Frankel", "birthPlace", "United_Kingdom")
GOLD_2 = ("Binignit", "country", "Philippines")


def kinds(missing, extra):
    return {k: len(v) for k, v in classify_errors(missing, extra).items()}


def test_same_subject_and_object_with_other_predicate_is_wrong_relation():
    wrong = ("Cyril_Frankel", "deathPlace", "United_Kingdom")
    result = classify_errors([GOLD_1], [wrong])
    assert result["wrong_relation"] == [(GOLD_1, wrong)]
    assert result["missing"] == result["extra"] == result["wrong_entity"] == []


def test_same_predicate_with_one_entity_changed_is_wrong_entity():
    wrong = ("Frank_de_Boer", "birthPlace", "United_Kingdom")
    result = classify_errors([GOLD_1], [wrong])
    assert result["wrong_entity"] == [(GOLD_1, wrong)]


def test_swapped_subject_and_object_is_wrong_entity():
    wrong = ("United_Kingdom", "birthPlace", "Cyril_Frankel")
    assert kinds([GOLD_1], [wrong])["wrong_entity"] == 1


def test_unrelated_prediction_is_extra_and_gold_is_missing():
    unrelated = ("Dessert", "country", "Philippines_2")
    other_gold = ("Alan_Shepard", "deathPlace", "California")
    counts = kinds([other_gold], [unrelated])
    assert counts == {"wrong_relation": 0, "wrong_entity": 0, "extra": 1, "missing": 1}


def test_each_gold_triple_is_paired_at_most_once():
    a = ("Cyril_Frankel", "deathPlace", "United_Kingdom")
    b = ("Cyril_Frankel", "nationality", "United_Kingdom")
    counts = kinds([GOLD_1], [a, b])
    assert counts == {"wrong_relation": 1, "wrong_entity": 0, "extra": 1, "missing": 0}


def test_wrong_relation_is_preferred_over_wrong_entity():
    gold_b = ("Cyril_Frankel", "birthPlace", "London")
    pred = ("Cyril_Frankel", "deathPlace", "United_Kingdom")
    result = classify_errors([gold_b, GOLD_1], [pred])
    assert result["wrong_relation"] == [(GOLD_1, pred)]
    assert result["missing"] == [gold_b]


def test_count_error_types_sums_over_samples_and_counts_malformed_texts():
    samples = [
        {"missing": [GOLD_1], "extra": [("Cyril_Frankel", "x", "United_Kingdom")], "malformed": False},
        {"missing": [GOLD_1, GOLD_2], "extra": [], "malformed": True},
    ]
    assert count_error_types(samples) == {
        "wrong_relation": 1,
        "wrong_entity": 0,
        "extra": 0,
        "missing": 2,
        "malformed_texts": 1,
    }
