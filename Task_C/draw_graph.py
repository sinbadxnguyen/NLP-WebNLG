"""Draw one entity's neighbourhood of the predicted knowledge graph as a static PNG.

Colour = who predicted the edge (first three validated categorical slots);
line style = right or wrong (solid: a gold triple of a source text, dashed: not),
so identity never relies on colour alone.
"""

import textwrap
from collections import defaultdict
from math import atan2, cos, degrees, pi, sin

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from knowledge_graph import edge_kind  # noqa: E402

MODEL_COLORS = {"A+B": "#257de0", "A": "#f47230", "B": "#00b894"}
MODEL_NAMES = {"A+B": "both A and B", "A": "A only", "B": "B only"}
TEXT, MUTED, BORDER = "#191919", "#666666", "#bbbbbb"
LABEL_AT = 0.53  # labels sit 53% of the way out from the center, along the edge
DASHED = (0, (4, 3))


def label_position(start, end, rad, t=0.5):
    """Point at parameter t on the matplotlib arc3 curve from start to end (curvature rad)."""
    (x1, y1), (x2, y2) = start, end
    cx = (x1 + x2) / 2 + rad * (y2 - y1)  # arc3 control point
    cy = (y1 + y2) / 2 - rad * (x2 - x1)
    u = 1 - t
    return u * u * x1 + 2 * u * t * cx + t * t * x2, u * u * y1 + 2 * u * t * cy + t * t * y2


def _readable_angle(start, end):
    """Edge direction in degrees, flipped so text is never upside down."""
    angle = degrees(atan2(end[1] - start[1], end[0] - start[0]))
    return angle - 180 if angle > 90 else angle + 180 if angle <= -90 else angle


def _name(entity):
    return textwrap.fill(entity.replace("_", " "), 22)


def relation_label(relation, max_len=16):
    """Split a long camelCase relation onto two lines at the boundary nearest its middle."""
    cuts = [i for i, ch in enumerate(relation) if i and ch.isupper()]
    if len(relation) <= max_len or not cuts:
        return relation
    cut = min(cuts, key=lambda i: abs(i - len(relation) / 2))
    return relation[:cut] + "\n" + relation[cut:]


def _layout(center, others):
    pos = {center: (0.0, 0.0)}
    for i, name in enumerate(others):
        angle = pi / 2 - 2 * pi * i / len(others)
        pos[name] = (cos(angle), sin(angle))
    return pos


def _draw_edge(ax, pos, triple, edge, rad, center):
    subject, relation, obj = triple
    models, correct = edge_kind(edge)
    color = MODEL_COLORS.get(models, MUTED)
    style = "solid" if correct else DASHED
    if subject == obj:  # self-loop: note it under the node
        x, y = pos[subject]
        ax.text(x, y - 0.13 + rad, f"↻ {relation}", ha="center", va="top", fontsize=8,
                color=TEXT, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, ls=style))
        return
    ax.annotate("", xy=pos[obj], xytext=pos[subject], arrowprops=dict(
        arrowstyle="-|>", color=color, lw=2, linestyle=style, mutation_scale=14,
        shrinkA=24, shrinkB=24, connectionstyle=f"arc3,rad={rad}"))
    t = LABEL_AT if subject == center else 1 - LABEL_AT
    x, y = label_position(pos[subject], pos[obj], rad, t)
    ax.text(x, y, relation_label(relation), ha="center", va="center", fontsize=8, color=TEXT,
            rotation=_readable_angle(pos[subject], pos[obj]), rotation_mode="anchor",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))


def _legend(ax, kinds):
    handles = [Line2D([], [], color=MODEL_COLORS[m], lw=2, label=MODEL_NAMES[m])
               for m in MODEL_COLORS if m in kinds]
    handles += [Line2D([], [], color=MUTED, lw=2, label="correct (gold triple)"),
                Line2D([], [], color=MUTED, lw=2, linestyle=DASHED, label="wrong")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles),
              frameon=False, fontsize=9, labelcolor=TEXT)


def draw_neighbourhood(edges, center, path):
    """Star layout: `center` in the middle, its neighbours on a circle, parallel edges curved."""
    stray = [t for t in edges if center not in (t[0], t[2])]
    if stray:
        raise ValueError(f"{len(stray)} edges do not touch {center}: {sorted(stray)[:3]}")
    others = sorted({e for t in edges for e in (t[0], t[2])} - {center})
    pos = _layout(center, others)
    parallel = defaultdict(list)
    for triple in sorted(edges):
        parallel[tuple(sorted((triple[0], triple[2])))].append(triple)

    fig, ax = plt.subplots(figsize=(10, 8.5))
    for pair, triples in parallel.items():
        for k, triple in enumerate(triples):
            rad = 0.0 if len(triples) == 1 else 0.22 * (k - (len(triples) - 1) / 2)
            if triple[0] != pair[0]:  # same side for both directions of one pair
                rad = -rad
            _draw_edge(ax, pos, triple, edges[triple], rad, center)
    for name, (x, y) in pos.items():
        is_center = name == center
        ax.text(x, y, _name(name), ha="center", va="center", fontsize=10 if is_center else 9,
                color=TEXT, fontweight="bold" if is_center else "normal", zorder=3,
                bbox=dict(boxstyle="round,pad=0.35", fc="#f2f2f2" if is_center else "white", ec=BORDER))
    _legend(ax, {edge_kind(e)[0] for e in edges.values()})
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
