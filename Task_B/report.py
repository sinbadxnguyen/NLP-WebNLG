"""Write a portable part-B submission after the selected model has run on test."""

import csv
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from webnlg import DATA, digest, dump, lines, load_split, read, save_lines, score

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


def plot_history(folder):
    h = read(folder / "history.json")["log_history"]
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    ax.plot(
        [x["step"] for x in h],
        [x["loss"] for x in h],
        alpha=0.24,
        color="#12716c",
        label="Optimizer step",
    )
    window = 30
    ax.plot(
        [x["step"] for x in h],
        [
            sum(y["loss"] for y in h[max(0, i - window + 1) : i + 1])
            / min(window, i + 1)
            for i in range(len(h))
        ],
        color="#12574e",
        label="30-step moving mean",
    )
    ax.set(
        xlabel="Optimizer step",
        ylabel="Answer cross-entropy",
        title=folder.name + " · Training loss",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "loss.png", dpi=165)
    plt.close(fig)


for mode in ("B1", "B2"):
    plot_history(runs / mode)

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
with (delivery / "breakdown.csv").open("w", newline="", encoding="utf8") as f:
    writer = csv.writer(f)
    writer.writerow(["model", "split", "by", "group", "n", *keys])
    for mode, split, _ in items:
        rows = load_split(split)
        outputs = {p["id"]: p for p in lines(runs / mode / (split + ".jsonl"))}
        for kind in ("triple_count", "domain"):
            groups = {}
            for row in rows:
                k = (
                    row["domain"]
                    if kind == "domain"
                    else (str(len(row["triples"])) if len(row["triples"]) < 3 else "3+")
                )
                groups.setdefault(k, []).append(row)
            for k, subset in sorted(groups.items()):
                m = score(subset, [outputs[r["id"]] for r in subset])
                writer.writerow(
                    [mode, split, kind, k, len(subset), *[m[key] for key in keys]]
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
        else "exact"
        if m["exact_set"]
        else "partial"
        if m["tp"]
        else "miss"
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

We used {config["model"]} at revision {config["revision"]}. B0 applies greedy decoding without
adaptation. B1 learns source-order triples. B2 learns lexicographically sorted triples from the
same initialization. B3 decodes the B2 adapter with a JSON schema, limiting each inner array to
three strings. Generation stops at EOS or 384 new tokens. The parser validates the final output.

Both training runs used 4-bit NF4 with double quantization and rank-16 LoRA (alpha 32, dropout
0.05) on attention and MLP projections. We masked prompt and padding tokens and supervised the
answer including EOS. The LM head runs only at positions predicting the answer.
We chose a 1.5B instruction model to fit the parameter limit and allow two independent GPU workers.
We used the Qwen chat tokenizer, a 512-token limit, seed 42, {config["args"]["num_train_epochs"]} epoch(s),
fused AdamW, learning rate 0.0002, cosine decay and 5% warmup. The selected training run
used {gpu}, maximum microbatch {batch} (1536 padded tokens per pass), effective batch 16. Logged process time across experiments was
{hours:.2f} summed worker-hours. This excludes setup, probes, and processes interrupted before logging.
It includes loading time. When workers overlap it is not elapsed wall time or billed quota.
The model has {config["trainable"][1]:,} parameters including {config["trainable"][0]:,} trainable parameters.
One group per epoch can contain fewer than 16 examples. See breakdown.csv for results by domain and triple count.

System prompt: {config["prompt"]}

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
Sorting changed validation micro F1 by {v["B2"]["micro_f1"] - v["B1"]["micro_f1"]:+.4f}.
Constrained decoding changed the invalid-output rate by {v["B3"]["parse_error"] - v["B2"]["parse_error"]:+.4f}.
The selected model missed {result["fn"]} gold triples and predicted {result["fp"]} unmatched triples
on test. Exact scoring can penalize differences in spelling, underscores and literal quoting.
These comparisons use one seed and do not establish statistical significance.

"""
for kind, row in examples.items():
    report += f"### {kind} ({row['id']})\n\n{row['text']}\n\nGold: `{dump(row['triples'])}`\n\nOutput: `{row['raw_output']}`\n\n"
(delivery / "part_B.md").write_text(report, encoding="utf8")
for name in ("B_for_C.jsonl", "selection.json", "plan.json"):
    shutil.copy(runs / name, delivery)
for name in ("stats.json", "tokens.json"):
    if (DATA / name).exists():
        shutil.copy(DATA / name, delivery)
for name in ("B0", "B1", "B2", "B3"):
    dest = delivery / name
    dest.mkdir(exist_ok=True)
    for p in (runs / name).glob("epoch-*/metrics.json"):
        shutil.copy(p, dest / (p.parent.name + "_metrics.json"))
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
    "pipeline.py",
    "core.py",
    "train.py",
    "evaluate.py",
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
shutil.make_archive("B_submission_ready", "zip", delivery)
Path("B_submission_ready.zip").replace("B_submission.zip")
print("B_submission.zip", winner, result)
