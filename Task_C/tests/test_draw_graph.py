"""Smoke tests for drawing a knowledge-graph neighbourhood."""

import pytest

from draw_graph import draw_neighbourhood, label_position, relation_label

EDGES = {
    ("Alan_Shepard", "birthPlace", "New_Hampshire"): {"sources": {"A": ["t-0"], "B": ["t-0"]}, "correct": True},
    ("Alan_Shepard", "deathPlace", "New_Hampshire"): {"sources": {"A": ["t-1"]}, "correct": False},
    ("NASA", "operator", "Alan_Shepard"): {"sources": {"B": ["t-2"]}, "correct": False},
    ("Alan_Shepard", "type", "Alan_Shepard"): {"sources": {"A": ["t-3"]}, "correct": False},
}


def test_label_sits_on_the_straight_line_midpoint_without_curvature():
    assert label_position((0, 0), (2, 0), 0.0) == pytest.approx((1, 0))


def test_label_moves_off_the_line_for_a_curved_edge():
    x, y = label_position((0, 0), (2, 0), 0.3)
    assert x == pytest.approx(1) and y == pytest.approx(-0.3)


def test_draw_writes_a_png(tmp_path):
    out = tmp_path / "kg.png"
    draw_neighbourhood(EDGES, "Alan_Shepard", out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_draw_rejects_edges_that_do_not_touch_the_center(tmp_path):
    with pytest.raises(ValueError, match="do not touch NASA_2"):
        draw_neighbourhood(EDGES, "NASA_2", tmp_path / "kg.png")


def test_label_position_follows_the_parameter_along_a_straight_edge():
    assert label_position((0, 0), (2, 0), 0.0, t=0.6) == pytest.approx((1.2, 0))


def test_short_relation_label_stays_on_one_line():
    assert relation_label("runwayName") == "runwayName"


def test_long_relation_label_splits_at_the_middle_camel_case_boundary():
    assert relation_label("elevationAboveTheSeaLevel") == "elevationAbove\nTheSeaLevel"
