"""Merge predicted triples from many texts into one labelled knowledge graph.

Each distinct (subject, relation, object) becomes one directed edge
subject -> object labelled with the relation. A merged edge keeps every model
that predicted it and every source text id, per model, plus whether it is a
gold triple of at least one of its source texts.
"""

from collections import defaultdict

from triple_scorer import join_by_id, parse_triples


def merge_edges(gold_rows, preds_by_model):
    """{(s, r, o): {"sources": {model: [ids]}, "correct": bool}}; malformed outputs add nothing."""
    gold_by_id = {row["id"]: {tuple(t) for t in row["triples"]} for row in gold_rows}
    sources = defaultdict(lambda: defaultdict(set))
    for model, preds in preds_by_model.items():
        for gold, pred in join_by_id(gold_rows, preds):
            for triple in parse_triples(pred["raw_output"]) or []:
                sources[tuple(triple)][model].add(gold["id"])
    edges = {}
    for triple, by_model in sources.items():
        ids = set().union(*by_model.values())
        edges[triple] = {
            "sources": {m: sorted(by_model[m]) for m in sorted(by_model)},
            "correct": any(triple in gold_by_id[i] for i in ids),
        }
    return edges


def edge_kind(edge):
    """('A+B' | 'A' | 'B' | ..., correct) — who predicted the edge and whether it is right."""
    return "+".join(edge["sources"]), edge["correct"]


def edge_rows(edges):
    """Flat rows for CSV, sorted by subject, relation, object."""
    models = sorted({m for edge in edges.values() for m in edge["sources"]})
    rows = []
    for (subject, relation, obj), edge in sorted(edges.items()):
        ids = sorted(set().union(*edge["sources"].values()))
        row = {
            "subject": subject,
            "relation": relation,
            "object": obj,
            "models": ";".join(edge["sources"]),
            "correct": edge["correct"],
            "n_sources": len(ids),
            "source_ids": ";".join(ids),
        }
        for model in models:
            row[f"{model.lower()}_ids"] = ";".join(edge["sources"].get(model, []))
        rows.append(row)
    return rows


def neighbourhood(edges, entity):
    """Edges whose subject or object is `entity`."""
    return {t: e for t, e in edges.items() if entity in (t[0], t[2])}


def suggest_centers(edges, min_edges=8, max_edges=16):
    """Entities whose neighbourhood fits the size window, best figure candidates first.

    Ranked by how many kinds of edge the neighbourhood shows (who predicted it x
    right/wrong), then by edges both models agree on, then size, then name.
    """
    incident = defaultdict(list)
    for triple, edge in edges.items():
        for entity in {triple[0], triple[2]}:
            incident[entity].append(edge)

    def rank(entity):
        group = incident[entity]
        kinds = {edge_kind(e) for e in group}
        agreed = sum(len(e["sources"]) > 1 for e in group)
        return (-len(kinds), -agreed, -len(group), entity)

    fits = [e for e, group in incident.items() if min_edges <= len(group) <= max_edges]
    return sorted(fits, key=rank)
