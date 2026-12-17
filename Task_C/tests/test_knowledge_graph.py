"""Tests for merging predicted triples into a labelled knowledge graph."""

import json

import pytest

from knowledge_graph import edge_kind, edge_rows, merge_edges, neighbourhood, suggest_centers

T1 = ["Alan_Shepard", "birthPlace", "New_Hampshire"]
T2 = ["Alan_Shepard", "deathPlace", "California"]
WRONG = ["Alan_Shepard", "deathPlace", "Texas"]


def gold(i, triples):
    return {"id": f"t-{i}", "domain": "Astronaut", "text": "...", "triples": triples}


def pred(i, raw):
    return {"id": f"t-{i}", "raw_output": raw if isinstance(raw, str) else json.dumps(raw)}


def build():
    golds = [gold(0, [T1, T2]), gold(1, [T1]), gold(2, [T2])]
    preds = {
        "A": [pred(0, [T1, T1, WRONG]), pred(1, [T1]), pred(2, "not json")],
        "B": [pred(0, [T1, T2]), pred(1, []), pred(2, [T2])],
    }
    return merge_edges(golds, preds)


def test_one_edge_per_distinct_triple():
    assert set(build()) == {tuple(T1), tuple(T2), tuple(WRONG)}


def test_duplicate_edges_keep_every_model_and_source_id():
    edge = build()[tuple(T1)]
    assert edge["sources"] == {"A": ["t-0", "t-1"], "B": ["t-0"]}


def test_malformed_output_adds_no_edges():
    assert build()[tuple(T2)]["sources"] == {"B": ["t-0", "t-2"]}


def test_edge_is_correct_when_it_is_gold_for_a_source_text():
    edges = build()
    assert edges[tuple(T1)]["correct"] is True
    assert edges[tuple(WRONG)]["correct"] is False


def test_merge_rejects_prediction_files_with_wrong_ids():
    with pytest.raises(ValueError, match="missing"):
        merge_edges([gold(0, [T1]), gold(1, [T1])], {"A": [pred(0, [T1])]})


def test_edge_kind_combines_agreement_and_correctness():
    edges = build()
    assert edge_kind(edges[tuple(T1)]) == ("A+B", True)
    assert edge_kind(edges[tuple(WRONG)]) == ("A", False)
    assert edge_kind(edges[tuple(T2)]) == ("B", True)


def test_edge_rows_flatten_for_csv_in_stable_order():
    rows = edge_rows(build())
    assert [r["relation"] for r in rows] == ["birthPlace", "deathPlace", "deathPlace"]
    first = rows[0]
    assert first == {
        "subject": "Alan_Shepard",
        "relation": "birthPlace",
        "object": "New_Hampshire",
        "models": "A;B",
        "correct": True,
        "n_sources": 2,
        "source_ids": "t-0;t-1",
        "a_ids": "t-0;t-1",
        "b_ids": "t-0",
    }


def test_neighbourhood_keeps_edges_touching_the_entity():
    edges = build()
    edges[("X", "p", "Y")] = {"sources": {"A": ["t-9"]}, "correct": False}
    assert set(neighbourhood(edges, "California")) == {tuple(T2)}
    assert len(neighbourhood(edges, "Alan_Shepard")) == 3


def test_suggest_centers_prefers_the_widest_mix_of_edge_kinds():
    edges = build()
    ranked = suggest_centers(edges, min_edges=1, max_edges=5)
    assert ranked[0] == "Alan_Shepard"  # A+B correct, A wrong, B correct
    assert "Texas" in ranked


def test_suggest_centers_respects_the_size_window():
    assert "Alan_Shepard" not in suggest_centers(build(), min_edges=1, max_edges=2)
