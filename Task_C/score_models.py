"""Score model A and model B on the shared WebNLG+ 2020 test set.

    python score_models.py                       # default inputs, writes results/
    python score_models.py --model A=path.jsonl --model B=other.jsonl

Writes results/test_scores.json and results/test_scores.md.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from triple_scorer import aggregate, load_jsonl, score_samples

TASK_C = Path(__file__).resolve().parent
REPO = TASK_C.parent
DEFAULT_GOLD = TASK_C / "data" / "test.jsonl"
DEFAULT_MODELS = {
    "A": REPO / "Task_A" / "results" / "A_for_C_test.jsonl",
    "B": REPO / "Task_B" / "results" / "B_for_C.jsonl",
}
COLUMNS = [
    ("Micro P", "precision"),
    ("Micro R", "recall"),
    ("Micro F1", "micro_f1"),
    ("Macro F1", "macro_f1"),
    ("Exact-set", "exact_set"),
    ("Malformed", "malformed_rate"),
]


def describe(path):
    """Repo-relative path (no local home folder in results) plus checksum."""
    path = Path(path).resolve()
    shown = path.relative_to(REPO) if path.is_relative_to(REPO) else path.name
    return {"path": str(shown), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def markdown_table(scores):
    head = "| Model | n | TP | FP | FN | " + " | ".join(c for c, _ in COLUMNS) + " |"
    rows = [head, "|" + "---|" * (5 + len(COLUMNS))]
    for name, m in scores.items():
        cells = [name, m["n"], m["tp"], m["fp"], m["fn"]]
        cells += [f"{100 * m[key]:.2f}%" for _, key in COLUMNS]
        rows.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(rows)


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
    ap.add_argument("--out", type=Path, default=TASK_C / "results")
    return ap.parse_args()


def main():
    args = parse_args()
    models = DEFAULT_MODELS
    if args.model:
        models = dict(args.model)
    try:
        gold = load_jsonl(args.gold)
    except (OSError, ValueError) as error:
        sys.exit(f"gold ({args.gold}): {error}")
    scores, inputs = {}, {"gold": describe(args.gold)}
    for name, path in models.items():
        try:
            scores[name] = aggregate(score_samples(gold, load_jsonl(path)))
        except (OSError, ValueError, KeyError) as error:
            sys.exit(f"model {name} ({path}): {error}")
        inputs[name] = describe(path)

    table = markdown_table(scores)
    print(table)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"inputs": inputs, "scores": scores}
    (args.out / "test_scores.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.out / "test_scores.md").write_text(
        f"# Test scores (strict, {len(gold)} texts)\n\n{table}\n", encoding="utf-8"
    )
    print(f"\nwrote {args.out / 'test_scores.json'} and {args.out / 'test_scores.md'}")


if __name__ == "__main__":
    main()
