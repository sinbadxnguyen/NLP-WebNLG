"""Pick and render same-ID examples comparing A, B and gold for each error type."""

from breakdown import overlap_type
from error_analysis import ERROR_TYPES, classify_errors

KINDS = ERROR_TYPES + ("overlap",)
TITLES = {
    "wrong_relation": "Wrong relation",
    "wrong_entity": "Wrong entity",
    "extra": "Extra (hallucinated) triple",
    "missing": "Missing triple",
    "overlap": "Overlapping relations (two relations on one entity pair)",
}
LABELS = {"wrong_relation": "wrong relation", "wrong_entity": "wrong entity"}


def _fmt(triple):
    return "(" + ", ".join(triple) + ")"


def _kinds(index, gold_rows, samples_by_model):
    """Error kinds any model shows on this text."""
    found = set()
    for samples in samples_by_model.values():
        sample = samples[index]
        errors = classify_errors(sample["missing"], sample["extra"])
        found |= {kind for kind, items in errors.items() if items}
    if found and overlap_type(gold_rows[index]["triples"]) == "EPO":
        found.add("overlap")
    return found


def pick_examples(gold_rows, samples_by_model, unseen):
    """For each error kind, the shortest seen-domain and unseen-domain text showing it.

    Returns (kind, gold_index) pairs; a text is used at most once.
    """
    kinds = [_kinds(i, gold_rows, samples_by_model) for i in range(len(gold_rows))]
    order = sorted(range(len(gold_rows)), key=lambda i: (len(gold_rows[i]["text"]), i))
    picks, used = [], set()
    for kind in KINDS:
        for want_unseen in (False, True):
            for i in order:
                is_unseen = gold_rows[i]["domain"] in unseen
                if i not in used and is_unseen == want_unseen and kind in kinds[i]:
                    picks.append((kind, i))
                    used.add(i)
                    break
    return picks


def render_example(kind, index, gold_rows, samples_by_model, unseen):
    """Markdown block: the sentence, gold triples, then each model's marked triples."""
    row = gold_rows[index]
    status = "unseen" if row["domain"] in unseen else "seen"
    out = [
        f"### {TITLES[kind]} · `{row['id']}` ({row['domain']}, {status})",
        "",
        f"> {row['text']}",
        "",
        "**Gold**",
        "",
        *[f"- {_fmt(t)}" for t in row["triples"]],
    ]
    for name, samples in samples_by_model.items():
        sample = samples[index]
        missed = {tuple(t) for t in sample["missing"]}
        correct = [t for t in dict.fromkeys(map(tuple, row["triples"])) if t not in missed]
        lines = [f"- ✓ {_fmt(t)}" for t in correct]
        if sample["malformed"]:
            lines.append("- ✗ malformed output, scored as an empty prediction")
        errors = classify_errors(sample["missing"], sample["extra"])
        for label_kind in ("wrong_relation", "wrong_entity"):
            for gold, pred in errors[label_kind]:
                lines.append(f"- ✗ {LABELS[label_kind]}: {_fmt(pred)} (gold {_fmt(gold)})")
        lines += [f"- ✗ extra: {_fmt(t)}" for t in errors["extra"]]
        lines += [f"- ✗ missed: {_fmt(t)}" for t in errors["missing"]]
        out += ["", f"**{name}** ({sample['tp']}/{sample['n_gold']} correct)", "", *lines]
    return "\n".join(out) + "\n"
