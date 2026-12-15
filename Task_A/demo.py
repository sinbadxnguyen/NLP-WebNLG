"""Load a trained part-A checkpoint and extract triples from your own sentences.

    python demo.py "The leader of Aarhus is Jacob Bundsgaard."
    python demo.py --run checkpoints/aug_uscore --beam 5 "Text one." "Text two."
    python demo.py --run checkpoints/aug_uscore --file texts.txt      # one text per line

--run is a folder holding best.pt and tokenizer/tokenizer.json (what train.py writes, or
the folder downloaded from the shared checkpoint link in README.md).
Runs on CPU if no GPU is available (about 1 s per sentence for the base model).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from text2triples.data import parse_triples  # noqa: E402
from text2triples.decoding import beam_search, greedy_decode  # noqa: E402
from text2triples.predict import load_model  # noqa: E402
from text2triples.tokenizer import Text2TripleTokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("texts", nargs="*", help="English sentences / paragraphs")
    ap.add_argument("--run", default="checkpoints/aug_uscore")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--file", default=None, help="text file, one input per line")
    ap.add_argument("--beam", type=int, default=None, help="beam size (default: the one chosen on validation)")
    ap.add_argument("--json", action="store_true", help="print one JSON object per input")
    args = ap.parse_args()

    texts = list(args.texts)
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            texts += [line.strip() for line in f if line.strip()]
    if not texts:
        ap.error("give at least one text or --file")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Text2TripleTokenizer.load(os.path.join(args.run, "tokenizer"))
    model, ck = load_model(args.run, args.ckpt, device)
    targs = ck["args"]
    beam = args.beam or targs.get("chosen_beam", 5)
    max_len = targs.get("max_gen_len", 256)

    for text in texts:
        ids = tok.encode(text)[: targs["max_src_len"] - 1] + [tok.eos_id]
        src = torch.tensor([ids], device=device)
        if beam > 1:
            out = beam_search(model, src, tok.bos_id, tok.eos_id, max_len, beam_size=beam)[0]
        else:
            out = greedy_decode(model, src, tok.bos_id, tok.eos_id, max_len)[0]
        raw = tok.decode(out)
        triples, ok = parse_triples(raw)
        if args.json:
            print(json.dumps({"text": text, "triples": [list(t) for t in triples], "well_formed": ok,
                              "model_output": raw}, ensure_ascii=False))
        else:
            print(f"\n{text}")
            for s, p, o in triples:
                print(f"  ({s} | {p} | {o})")
            if not ok:
                print(f"  [malformed output] {raw}")


if __name__ == "__main__":
    main()
