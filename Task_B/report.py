"""Write a portable part-B submission after the selected model has run on test."""

from pathlib import Path
import csv
import shutil
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from webnlg import read, lines, load_split, score, save_lines, DATA, dump, digest

runs = Path("runs")
selection = read(runs / "selection.json")
winner = selection["winner"]
source = runs / winner
weights = runs / ("B2" if winner == "B3" else winner)
test = load_split("test")
preds = lines(runs / "B_for_C.jsonl")
result = score(test, preds)
assert result == read(source / "test_metrics.json")
delivery = Path("B_submission")
delivery.mkdir(exist_ok=True)
keys = ["precision", "recall", "micro_f1", "macro_f1", "exact_set", "parse_error"]
table = [
    "| Model | Split | " + " | ".join(keys) + " |",
    "|---|---|" + "---:|" * len(keys),
]
items = [(mode, "validation", m) for mode, m in selection["validation"].items()]
items.append((winner, "test", result))
with (delivery / "metrics.csv").open("w", newline="", encoding="utf8") as f:
    writer = csv.writer(f)
    writer.writerow(["model", "split", *keys])
    for mode, split, metrics in items:
        writer.writerow([mode, split, *[metrics[k] for k in keys]])
        table.append(
            "| "
            + mode
            + " | "
            + split
            + " | "
            + " | ".join(f"{metrics[k]:.4f}" for k in keys)
            + " |"
        )
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(
    list(selection["validation"]),
    [m["micro_f1"] for m in selection["validation"].values()],
    color="#14695d",
)
ax.set(ylabel="Validation micro F1", ylim=(0, 1))
fig.tight_layout()
fig.savefig(delivery / "comparison.png", dpi=170)
plt.close(fig)
examples = {}
by_id = {p["id"]: p for p in preds}
for row in test:
    p = by_id[row["id"]]
    m = score([row], [p])
    kind = (
        "invalid"
        if m["parse_error"]
        else "exact" if m["exact_set"] else "partial" if m["tp"] else "miss"
    )
    if kind not in examples:
        examples[kind] = dict(kind=kind, **row, raw_output=p["raw_output"])
save_lines(delivery / "examples.jsonl", examples.values())
config = read(weights / "config.json")
sessions = [
    s
    for folder in ("B0", "B1", "B2", "B3")
    for s in lines(runs / folder / "sessions.jsonl")
    if s["action"] != "demo"
]
hours = sum(s["seconds"] for s in sessions) / 3600
batch = config["args"]["per_device_train_batch_size"]
gpu = config["gpu"]
report = f"""# Part B. Supervised text-to-triples extraction

## Data and method
We reversed the English GEM WebNLG+ 2020 mapping. Training uses all 35,426 verbalizations.
Validation (1,667) and test (1,779) use the first verbalization per entry. After case folding and
whitespace normalization, eight distinct training texts also occur in validation. We retained
the official partitions. No normalized training text occurs in test.

We used {config['model']} at revision {config['revision']}. B0 applies greedy decoding without
adaptation. B1 learns source-order triples. B2 learns lexicographically sorted triples from the
same initialization. B3 decodes the B2 adapter with a JSON schema, limiting each inner array to
three strings. Generation stops at EOS or 384 new tokens. The parser validates the final output.

Both training runs used 4-bit NF4 with double quantization and rank-16 LoRA (alpha 32, dropout
0.05) on attention and MLP projections. We masked prompt and padding tokens and supervised the
answer including EOS. We used the Qwen chat tokenizer, a 512-token limit, seed 42, three epochs,
paged AdamW 8-bit, learning rate 0.0002, cosine decay and 5% warmup. The selected training run
used {gpu}, microbatch {batch}, effective batch 16. Logged process time across experiments was
{hours:.2f} GPU-hours, excluding sessions terminated before logging. Billing depends on the runtime.

System prompt: {config['prompt']}

## Results
We selected each adapter by epoch-end validation micro F1. Among the supervised variants,
{winner} had the highest validation micro F1 (ties favor the earlier variant).
Only this variant was evaluated on test. Exact string matches require all three fields.
Duplicates and triple order are ignored. Malformed answers count as empty predictions and
are recorded separately.

""" + "\n".join(table)
v = selection["validation"]
report += f"""

## Error analysis
Sorting changed validation micro F1 by {v['B2']['micro_f1']-v['B1']['micro_f1']:+.4f}.
Constrained decoding changed the invalid-output rate by {v['B3']['parse_error']-v['B2']['parse_error']:+.4f}.
The selected model missed {result['fn']} gold triples and predicted {result['fp']} unmatched triples
on test. Exact scoring can penalize differences in spelling, underscores and literal quoting.
These comparisons use one seed and do not establish statistical significance.

"""
for kind, row in examples.items():
    report += f"### {kind} ({row['id']})\n\n{row['text']}\n\nGold: `{dump(row['triples'])}`\n\nOutput: `{row['raw_output']}`\n\n"
(delivery / "part_B.md").write_text(report, encoding="utf8")
for name in ("B_for_C.jsonl", "selection.json"):
    shutil.copy(runs / name, delivery)
for name in ("stats.json", "tokens.json"):
    if (DATA / name).exists():
        shutil.copy(DATA / name, delivery)
for name in ("B0", "B1", "B2", "B3"):
    dest = delivery / name
    dest.mkdir(exist_ok=True)
    for f in (runs / name).iterdir():
        if f.is_file():
            shutil.copy(f, dest)
shutil.copytree(weights / "adapter", delivery / "adapter", dirs_exist_ok=True)
for name in (
    "model_b.py",
    "webnlg.py",
    "demo.py",
    "requirements.txt",
    "README.md",
    "run.py",
    "report.py",
    "audit.py",
    "check.py",
):
    shutil.copy(name, delivery)
(delivery / "sha256.txt").write_text(
    "".join(
        f"{digest(f)}  {f.relative_to(delivery)}\n"
        for f in sorted(delivery.rglob("*"))
        if f.is_file() and f.name != "sha256.txt"
    ),
    encoding="utf8",
)
shutil.make_archive("B_submission", "zip", delivery)
print("B_submission.zip", winner, result)
