"""Make a shareable, inference-only copy of a training run.

    python tools/export_checkpoint.py kaggle_results/aug_uscore/partA/runs/aug_uscore checkpoints/aug_uscore --beam 3

Keeps the model weights (fp32, bit-identical predictions), model config, training args,
epoch and the tokenizer; drops the optimizer / scheduler state (2/3 of best.pt).
Writes <out>/best.pt, <out>/tokenizer/, <out>/run_info.json and <out>/SHA256SUMS.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil

import torch


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--beam", type=int, default=None, help="beam size chosen on validation (stored for demo.py)")
    a = ap.parse_args()
    ck = torch.load(os.path.join(a.run, "best.pt"), map_location="cpu")
    args = dict(ck["args"])
    if a.beam:
        args["chosen_beam"] = a.beam
    os.makedirs(a.out, exist_ok=True)
    torch.save({"model": ck["model"], "config": ck["config"], "args": args, "epoch": ck["epoch"]},
               os.path.join(a.out, "best.pt"))
    shutil.copytree(os.path.join(a.run, "tokenizer"), os.path.join(a.out, "tokenizer"), dirs_exist_ok=True)
    if os.path.exists(os.path.join(a.run, "run_info.json")):
        shutil.copy(os.path.join(a.run, "run_info.json"), a.out)
    files = ["best.pt", "tokenizer/tokenizer.json", "tokenizer/special_tokens.json"]
    with open(os.path.join(a.out, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as f:
        for name in files:
            f.write(f"{sha256(os.path.join(a.out, name))}  {name}\n")
    mb = os.path.getsize(os.path.join(a.out, "best.pt")) / 2 ** 20
    print(f"wrote {a.out} (best.pt {mb:.0f} MB, epoch {ck['epoch']})")


if __name__ == "__main__":
    main()
