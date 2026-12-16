"""Block diagram of the part-A model for the report.

    python tools/plot_architecture.py --out figures/architecture.png
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

C_ATT, C_FFN, C_NORM, C_EMB, C_OUT, C_COPY = "#f6d7a7", "#c7e3f6", "#e6e6e6", "#d9f2d0", "#f4c7c3", "#e3d4f5"


def box(ax, x, y, w, h, text, color, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#444", lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, style="-|>", color="#333", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=10,
                                 color=color, lw=1.0, linestyle=ls))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/architecture.png")
    a = ap.parse_args()
    fig, ax = plt.subplots(figsize=(8.6, 9.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.6, 10.4)
    ax.axis("off")
    W = 3.0
    ex, dx = 0.6, 5.6  # encoder / decoder column x

    # inputs
    box(ax, ex, 0.2, W, 0.45, "English text  (byte-level BPE ids)", "white")
    box(ax, dx, 0.2, W, 0.45, "<bos> y1 ... y(t-1)  (shifted right)", "white")
    for x in (ex, dx):
        box(ax, x, 0.95, W, 0.5, "Token embedding x sqrt(d_model)\n(shared, tied)", C_EMB)
        box(ax, x, 1.7, W, 0.45, "+ sinusoidal positional encoding", C_EMB)
        arrow(ax, x + W / 2, 0.65, x + W / 2, 0.95)
        arrow(ax, x + W / 2, 1.45, x + W / 2, 1.7)

    # encoder stack
    ax.add_patch(FancyBboxPatch((ex - 0.25, 2.45), W + 0.5, 2.65, boxstyle="round,pad=0.02",
                                fc="none", ec="#777", ls="--"))
    ax.text(ex - 0.35, 3.8, "N = 6", rotation=90, va="center", ha="right", fontsize=10, fontweight="bold")
    box(ax, ex, 2.65, W, 0.6, "Multi-head self-attention\n(8 heads, padding mask)", C_ATT)
    box(ax, ex, 3.35, W, 0.35, "Add & LayerNorm", C_NORM)
    box(ax, ex, 3.9, W, 0.6, "Position-wise FFN\n512 -> 2048 -> 512, ReLU", C_FFN)
    box(ax, ex, 4.6, W, 0.35, "Add & LayerNorm", C_NORM)
    for y1, y2 in ((2.15, 2.65), (3.25, 3.35), (3.7, 3.9), (4.5, 4.6)):
        arrow(ax, ex + W / 2, y1, ex + W / 2, y2)
    ax.text(ex + W / 2, 5.45, "encoder memory M", ha="center", fontsize=9, style="italic")
    arrow(ax, ex + W / 2, 4.95, ex + W / 2, 5.32)

    # decoder stack
    ax.add_patch(FancyBboxPatch((dx - 0.25, 2.45), W + 0.5, 3.9, boxstyle="round,pad=0.02",
                                fc="none", ec="#777", ls="--"))
    ax.text(dx + W + 0.35, 4.6, "N = 6", rotation=90, va="center", ha="left", fontsize=10, fontweight="bold")
    box(ax, dx, 2.65, W, 0.6, "Masked multi-head self-attention\n(causal + padding mask)", C_ATT)
    box(ax, dx, 3.35, W, 0.35, "Add & LayerNorm", C_NORM)
    box(ax, dx, 3.9, W, 0.6, "Encoder-decoder cross-attention\n(Q: decoder, K/V: M)", C_ATT)
    box(ax, dx, 4.6, W, 0.35, "Add & LayerNorm", C_NORM)
    box(ax, dx, 5.15, W, 0.6, "Position-wise FFN\n512 -> 2048 -> 512, ReLU", C_FFN)
    box(ax, dx, 5.85, W, 0.35, "Add & LayerNorm", C_NORM)
    for y1, y2 in ((2.15, 2.65), (3.25, 3.35), (3.7, 3.9), (4.5, 4.6), (4.95, 5.15), (5.75, 5.85)):
        arrow(ax, dx + W / 2, y1, dx + W / 2, y2)
    arrow(ax, ex + W - 0.3, 5.45, dx, 4.2, color="#b35900")

    # output
    box(ax, dx, 7.25, W, 0.55, "Output projection (tied embedding)\n+ softmax  ->  P_vocab", C_OUT)
    arrow(ax, dx + W / 2, 6.2, dx + W / 2, 7.25)
    box(ax, dx, 8.2, W, 0.8, "Copy head (optional, Sec. IV-C)\nP = p_gen P_vocab + (1-p_gen) P_copy", C_COPY)
    arrow(ax, dx + W / 2, 7.8, dx + W / 2, 8.2, ls="--")
    arrow(ax, ex + W / 2, 5.62, dx, 8.6, color="#7a4fb3", ls="--")
    box(ax, dx, 9.4, W, 0.75, "next token  ->  linearised triples\n<S> s <P> p <O> o <S> ...", "white")
    arrow(ax, dx + W / 2, 9.0, dx + W / 2, 9.4)
    ax.text(ex + W / 2, 9.75, "Training: teacher forcing,\nlabel-smoothed cross-entropy\n"
            "Inference: greedy / beam search,\nautoregressive until <eos>",
            ha="center", va="center", fontsize=8.5,
            bbox=dict(boxstyle="round", fc="#fafafa", ec="#999"))
    ax.text(ex + W / 2, -0.25, "ENCODER", ha="center", fontsize=11, fontweight="bold")
    ax.text(dx + W / 2, -0.25, "DECODER", ha="center", fontsize=11, fontweight="bold")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(a.out, dpi=220, bbox_inches="tight")
    print("saved", a.out)


if __name__ == "__main__":
    main()
