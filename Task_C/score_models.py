"""Score model A and model B on the shared WebNLG+ 2020 test set.

    python score_models.py                       # default inputs, writes results/
    python score_models.py --model A=path.jsonl --model B=other.jsonl

Writes to results/:
  test_scores.json / .md   overall metrics and input checksums
  comparison.md            breakdowns (triple count, seen/unseen, overlap, domain)
                           and error-type counts
  breakdown.csv            every breakdown row, one per model and group
  error_examples.md        same-ID A / B / gold examples per error type
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from breakdown import unseen_domains
from error_examples import pick_examples, render_example
from report_tables import breakdowns, error_table, group_table, overall_table, write_breakdown_csv
from triple_scorer import aggregate, load_jsonl, score_samples

TASK_C = Path(__file__).resolve().parent
REPO = TASK_C.parent
DEFAULT_GOLD = TASK_C / "data" / "test.jsonl"
DEFAULT_MODELS = {
    "A": REPO / "Task_A" / "results" / "A_for_C_test.jsonl",
    "B": REPO / "Task_B" / "results" / "B_for_C.jsonl",
}
DEFAULT_STATS = REPO / "Task_B" / "results" / "stats.json"
SECTIONS = {
    "triple_count": "By number of gold triples per text",
    "seen_unseen": "Seen vs unseen domains",
    "overlap": "By entity overlap among gold triples (EPO: shared entity pair, SEO: shared entity)",
    "domain": "By domain (* = unseen in training)",
}


def describe(path):
    """Repo-relative path (no local home folder in results) plus checksum."""
    path = Path(path).resolve()
    shown = path.relative_to(REPO) if path.is_relative_to(REPO) else path.name
    return {"path": str(shown), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def model_spec(text):
    name, sep, path = text.partition("=")
    if not (name and sep and path):
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got {text!r}")
    return name, Path(path)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    ap.add_argument("--model", action="append", type=model_spec, metavar="NAME=PATH",
                    help="prediction file; repeatable (default: A and B from the repo)")
    ap.add_argument("--stats", type=Path, default=DEFAULT_STATS,
                    help="Task B stats.json; its train domains define seen vs unseen")
    ap.add_argument("--out", type=Path, default=TASK_C / "results")
    return ap.parse_args()


def main():
    args = parse_args()
    models = DEFAULT_MODELS
    if args.model:
        models = dict(args.model)
    try:
        gold = load_jsonl(args.gold)
        unseen = unseen_domains(args.stats, gold)
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"gold or stats: {error}")
    samples, scores, inputs = {}, {}, {"gold": describe(args.gold), "stats": describe(args.stats)}
    for name, path in models.items():
        try:
            samples[name] = score_samples(gold, load_jsonl(path))
        except (OSError, ValueError, KeyError) as error:
            sys.exit(f"model {name} ({path}): {error}")
        scores[name] = aggregate(samples[name])
        inputs[name] = describe(path)

    table = overall_table(scores)
    print(table)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    report = {"inputs": inputs, "unseen_domains": sorted(unseen), "scores": scores}
    (out / "test_scores.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    header = f"# Test scores (strict, {len(gold)} texts, values in %)\n\n"
    (out / "test_scores.md").write_text(header + table + "\n", encoding="utf-8")

    tables = breakdowns(gold, samples, unseen)
    write_breakdown_csv(out / "breakdown.csv", scores, tables)
    parts = [header + table]
    parts += [f"## {SECTIONS[by]}\n\n{group_table(per_model)}" for by, per_model in tables.items()]
    parts.append("## Error types (triple counts)\n\n" + error_table(gold, samples, unseen))
    (out / "comparison.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")

    picks = pick_examples(gold, samples, unseen)
    blocks = [render_example(kind, i, gold, samples, unseen) for kind, i in picks]
    intro = "# Same-ID error examples (A vs B vs gold)\n\nShortest seen and unseen text per error type.\n"
    (out / "error_examples.md").write_text("\n".join([intro] + blocks), encoding="utf-8")
    print(f"\nwrote test_scores, comparison.md, breakdown.csv, error_examples.md to {out}")


if __name__ == "__main__":
    main()
