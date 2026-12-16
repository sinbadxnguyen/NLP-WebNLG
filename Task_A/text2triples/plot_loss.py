"""Plot training curves for the report.

    python -m text2triples.plot_loss runs/base [runs/prenorm ...] --out figures/loss.png
"""
from __future__ import annotations

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="figures/loss.png")
    args = ap.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for run in args.runs:
        name = os.path.basename(os.path.normpath(run))
        steps = read_csv(os.path.join(run, "train_log.csv"))
        axes[0].plot([int(r["step"]) for r in steps], [float(r["train_loss"]) for r in steps], label=name, lw=1)
        ep = read_csv(os.path.join(run, "epoch_log.csv"))
        e = [int(r["epoch"]) for r in ep]
        axes[1].plot(e, [float(r["train_loss"]) for r in ep], "--", label=f"{name} train")
        axes[1].plot(e, [float(r["val_loss"]) for r in ep], "-", label=f"{name} val")
        f1 = [(int(r["epoch"]), float(r["val_micro_f1"])) for r in ep if r["val_micro_f1"]]
        if f1:
            axes[2].plot(*zip(*f1), marker="o", ms=3, label=name)
    axes[0].set(title="Training loss (label-smoothed CE) per step", xlabel="update step", ylabel="loss")
    axes[1].set(title="Token NLL per epoch", xlabel="epoch", ylabel="cross-entropy")
    axes[2].set(title="Validation micro-F1 (greedy)", xlabel="epoch", ylabel="F1")
    for a in axes:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print("saved", args.out)


if __name__ == "__main__":
    main()
