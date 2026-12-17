"""Tests for choosing and rendering same-ID A/B/gold error examples."""

import json

from error_examples import pick_examples, render_example
from triple_scorer import score_samples

G1 = ["Cyril_Frankel", "birthPlace", "United_Kingdom"]
G2 = ["Binignit", "country", "Philippines"]
G3 = ["Binignit", "course", "Dessert"]


def row(i, domain, triples, text="t"):
    return {"id": f"t-{i}", "domain": domain, "text": text, "triples": triples}


def pred(i, triples):
    return {"id": f"t-{i}", "raw_output": json.dumps(triples)}


def setup():
    gold = [
        row(0, "Film", [G1], text="long unseen sentence"),
        row(1, "Food", [G2, G3], text="seen"),
        row(2, "Film", [G1], text="short"),
        row(3, "Food", [G2], text="ok"),
    ]
    wrong_entity = ["Frank_de_Boer", "birthPlace", "United_Kingdom"]
    a = [pred(0, [wrong_entity]), pred(1, [G2, ["Dessert", "country", "Philippines"]]),
         pred(2, [wrong_entity]), pred(3, [G2])]
    b = [pred(0, [G1]), pred(1, [G2, G3]), pred(2, [G1]), pred(3, [G2])]
    samples = {"A": score_samples(gold, a), "B": score_samples(gold, b)}
    return gold, samples


def test_picks_shortest_seen_and_unseen_text_for_each_error_type():
    gold, samples = setup()
    picks = pick_examples(gold, samples, unseen={"Film"})
    assert ("wrong_entity", 2) in picks  # shortest unseen text with that error
    assert ("missing", 1) in picks or ("extra", 1) in picks


def test_never_reuses_a_text_across_error_types():
    gold, samples = setup()
    picked = [i for _, i in pick_examples(gold, samples, unseen={"Film"})]
    assert len(picked) == len(set(picked))


def test_correct_texts_are_never_picked():
    gold, samples = setup()
    assert 3 not in [i for _, i in pick_examples(gold, samples, unseen={"Film"})]


def test_render_marks_each_models_triples_against_gold():
    gold, samples = setup()
    text = render_example("wrong_entity", 2, gold, samples, unseen={"Film"})
    assert "t-2" in text and "Film, unseen" in text
    assert "✗ wrong entity" in text  # A's prediction
    assert "✓ (Cyril_Frankel, birthPlace, United_Kingdom)" in text  # B's prediction
