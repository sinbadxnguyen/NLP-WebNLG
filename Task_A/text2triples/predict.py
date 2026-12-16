"""Decode a split with a trained checkpoint and score it (tasks A4, A5).

Compare decoding strategies on VALIDATION (choose the config here, never on test):
    python -m text2triples.predict --run runs/base --split validation --beam_sizes 1,3,5,8

Then export the test predictions with the chosen config:
    python -m text2triples.predict --run runs/base --split test --beam_sizes 4

For every beam size it writes, inside <run>/predictions/:
    <split>_beam<k>.jsonl          one line per text: id, text, category, gold, raw_output, pred, parse_ok
    <split>_beam<k>_for_C.jsonl    hand-off for member C, same schema as Task B (see export.py)
    <split>_beam<k>_metrics.json   micro/macro scores + breakdown by #triples and category
and a summary table <split>_decoding_comparison.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import torch

from .augment import build_val_aug
from .data import TripleDataset, load_examples
from .export import write_for_c
from .generate import generate_records
from .metrics import score, short
from .model import Transformer, TransformerConfig
from .tokenizer import Text2TripleTokenizer


def load_model(run_dir: str, ckpt: str, device):
    ck = torch.load(os.path.join(run_dir, ckpt), map_location=device)
    model = Transformer(TransformerConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training output folder")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--split", default="validation", choices=["train", "validation", "validation_aug", "test"],
                    help="validation_aug = entity-substituted validation (augment.build_val_aug)")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--beam_sizes", default="1", help="comma list; 1 = greedy")
    ap.add_argument("--length_penalty", type=float, default=0.6)
    ap.add_argument("--max_gen_len", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Text2TripleTokenizer.load(os.path.join(args.run, "tokenizer"))
    model, ck = load_model(args.run, args.ckpt, device)
    targs = ck["args"]
    max_gen = args.max_gen_len or targs.get("max_gen_len", 256)
    amp = torch.float16 if args.fp16 and device.type == "cuda" else None

    if args.split == "validation_aug":
        ex = build_val_aug(load_examples("train", args.data_dir, args.cache_dir),
                           load_examples("validation", args.data_dir, args.cache_dir), targs.get("seed", 42))
    else:
        ex = load_examples(args.split, args.data_dir, args.cache_dir)
    if args.limit:
        ex = ex[: args.limit]
    ds = TripleDataset(ex, tok, targs["max_src_len"], targs["max_tgt_len"], targs.get("split_underscore", False))
    out_dir = os.path.join(args.run, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[predict] {args.split}: {len(ex)} texts | ckpt epoch {ck['epoch']} | device {device}")

    rows = []
    for k in [int(x) for x in args.beam_sizes.split(",")]:
        t0 = time.time()
        recs = generate_records(model, ds, tok, device, max_gen, beam_size=k,
                                length_penalty=args.length_penalty,
                                batch_size=args.batch_size if k == 1 else max(1, args.batch_size // k),
                                amp_dtype=amp)
        dt = time.time() - t0
        m = score(recs)
        m["lenient_micro_f1"] = score(recs, strict=False)["micro_f1"]
        m.update({"split": args.split, "beam_size": k, "length_penalty": args.length_penalty if k > 1 else None,
                  "max_gen_len": max_gen, "checkpoint": args.ckpt, "ckpt_epoch": ck["epoch"],
                  "decode_time_s": round(dt, 1)})
        base = os.path.join(out_dir, f"{args.split}_beam{k}")
        with open(base + ".jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        write_for_c(recs, base + "_for_C.jsonl")
        with open(base + "_metrics.json", "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2)
        print(f"  beam={k:<2d} {short(m)}  ({dt:.0f}s)")
        rows.append([k, *(f"{m[x]:.4f}" for x in ("micro_p", "micro_r", "micro_f1", "macro_f1",
                                                    "exact_set_acc", "parse_error_rate")), f"{dt:.1f}"])

    with open(os.path.join(out_dir, f"{args.split}_decoding_comparison.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["beam_size", "micro_p", "micro_r", "micro_f1", "macro_f1", "exact_set_acc",
                    "parse_error_rate", "decode_time_s"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
