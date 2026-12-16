"""Markdown and CSV tables for the A vs B comparison."""

import csv

from breakdown import group_scores, overlap_type, size_bucket
from error_analysis import ERROR_TYPES, count_error_types

METRICS = [
    ("Micro P", "precision"),
    ("Micro R", "recall"),
    ("Micro F1", "micro_f1"),
    ("Macro F1", "macro_f1"),
    ("Exact-set", "exact_set"),
    ("Malformed", "malformed_rate"),
]
GROUP_METRICS = [("P", "precision"), ("R", "recall"), ("F1", "micro_f1")]


def groupings(unseen):
    """Name -> function(gold_row) giving the row's group."""
    return {
        "triple_count": lambda row: size_bucket(len(row["triples"])),
        "seen_unseen": lambda row: "unseen" if row["domain"] in unseen else "seen",
        "overlap": lambda row: overlap_type(row["triples"]),
        "domain": lambda row: row["domain"] + (" *" if row["domain"] in unseen else ""),
    }


def pct(value):
    return f"{100 * value:.2f}"


def overall_table(scores):
    head = "| Model | n | TP | FP | FN | " + " | ".join(c for c, _ in METRICS) + " |"
    rows = [head, "|" + "---|" * (5 + len(METRICS))]
    for name, m in scores.items():
        cells = [name, m["n"], m["tp"], m["fp"], m["fn"]] + [pct(m[k]) for _, k in METRICS]
        rows.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(rows)


def breakdowns(gold, samples_by_model, unseen):
    """{grouping: {model: {group: metrics}}}"""
    return {
        by: {name: group_scores(gold, samples, key) for name, samples in samples_by_model.items()}
        for by, key in groupings(unseen).items()
    }


def group_table(per_model):
    models = list(per_model)
    head = ["Group", "n"] + [f"{m} {label}" for m in models for label, _ in GROUP_METRICS]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for group, first in per_model[models[0]].items():
        cells = [group, str(first["n"])]
        cells += [pct(per_model[m][group][key]) for m in models for _, key in GROUP_METRICS]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def error_table(gold, samples_by_model, unseen):
    """Error-type counts per model, over all texts and split into seen/unseen domains."""
    head = ["Model", "Split", "Texts"] + list(ERROR_TYPES) + ["malformed_texts"]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, samples in samples_by_model.items():
        splits = {
            "all": samples,
            "seen": [s for r, s in zip(gold, samples) if r["domain"] not in unseen],
            "unseen": [s for r, s in zip(gold, samples) if r["domain"] in unseen],
        }
        for split, subset in splits.items():
            counts = count_error_types(subset)
            cells = [name, split, str(len(subset))] + [str(counts[k]) for k in head[3:]]
            rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def write_breakdown_csv(path, overall, tables):
    keys = [k for _, k in METRICS]
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "by", "group", "n", "tp", "fp", "fn"] + keys)
        for name, m in overall.items():
            writer.writerow([name, "all", "all", m["n"], m["tp"], m["fp"], m["fn"]]
                            + [f"{m[k]:.6f}" for k in keys])
        for by, per_model in tables.items():
            for name, groups in per_model.items():
                for group, m in groups.items():
                    writer.writerow([name, by, group.rstrip(" *"), m["n"], m["tp"], m["fp"], m["fn"]]
                                    + [f"{m[k]:.6f}" for k in keys])
