"""Build the knowledge graph from A's and B's test predictions.

    python build_knowledge_graph.py                    # auto-picked figure center
    python build_knowledge_graph.py --center Aaron_Turner

Writes to results/knowledge_graph/:
  edges.csv                every merged edge with its models and source ids per model
  summary.md               edge counts by model agreement and correctness,
                           suggested figure centers
  subgraph_<center>.csv    the edges drawn in the figure
and figures/knowledge_graph_<center>.png.
"""

import argparse
import csv
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from draw_graph import draw_neighbourhood
from knowledge_graph import edge_kind, edge_rows, merge_edges, neighbourhood, suggest_centers
from score_models import DEFAULT_GOLD, DEFAULT_MODELS, TASK_C, model_spec
from triple_scorer import load_jsonl


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary(edges, centers, center):
    kinds = Counter(edge_kind(e) for e in edges.values())
    lines = [
        "# Predicted knowledge graph (test set)",
        "",
        f"{len(edges)} distinct edges (subject -> object, labelled with the relation), "
        f"{sum(e['correct'] for e in edges.values())} of them gold triples of a source text.",
        "",
        "| Predicted by | Correct | Wrong | Total |",
        "|---|---|---|---|",
    ]
    for models in sorted({m for m, _ in kinds}, key=lambda m: (-len(m), m)):
        right, wrong = kinds[(models, True)], kinds[(models, False)]
        lines.append(f"| {models} | {right} | {wrong} | {right + wrong} |")
    lines += ["", f"Figure center: **{center}** ({len(neighbourhood(edges, center))} edges).",
              "", "Top suggested centers (widest mix of edge kinds, 8-16 edges):", ""]
    lines += [f"{i}. {name}" for i, name in enumerate(centers[:10], 1)]
    return "\n".join(lines) + "\n"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    ap.add_argument("--model", action="append", type=model_spec, metavar="NAME=PATH")
    ap.add_argument("--center", help="entity to draw (default: top suggestion)")
    ap.add_argument("--out", type=Path, default=TASK_C / "results" / "knowledge_graph")
    ap.add_argument("--figures", type=Path, default=TASK_C / "figures")
    return ap.parse_args()


def main():
    args = parse_args()
    models = dict(args.model) if args.model else DEFAULT_MODELS
    try:
        gold = load_jsonl(args.gold)
        edges = merge_edges(gold, {name: load_jsonl(path) for name, path in models.items()})
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"cannot build graph: {error}")
    centers = suggest_centers(edges)
    center = args.center or (centers[0] if centers else None)
    sub = neighbourhood(edges, center) if center else {}
    if not sub:
        sys.exit(f"no edges touch center {center!r}")

    args.out.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    words = re.sub(r"\W+", "_", center)  # separators first, so dashes are kept as "_"
    slug = unicodedata.normalize("NFKD", words).encode("ascii", "ignore").decode().strip("_")
    write_csv(args.out / "edges.csv", edge_rows(edges))
    write_csv(args.out / f"subgraph_{slug}.csv", edge_rows(sub))
    (args.out / "summary.md").write_text(summary(edges, centers, center), encoding="utf-8")
    figure = args.figures / f"knowledge_graph_{slug}.png"
    draw_neighbourhood(sub, center, figure)
    print((args.out / "summary.md").read_text(encoding="utf-8"))
    print(f"wrote {args.out} and {figure}")


if __name__ == "__main__":
    main()
