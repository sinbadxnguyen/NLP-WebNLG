"""Inference from a standalone submission or an explicitly selected adapter."""

import argparse
from pathlib import Path

from model_b import base, predict, tokenizer
from peft import PeftModel
from webnlg import dump, read

parser = argparse.ArgumentParser()
parser.add_argument("text")
parser.add_argument("--adapter", type=Path, default=Path("adapter"))
parser.add_argument("--cpu", action="store_true")
parser.add_argument("--constrained", action="store_true")
args = parser.parse_args()
selected = args.adapter.parent / "selection.json"
use_schema = args.constrained or (
    selected.exists() and read(selected)["winner"] == "B3"
)
model = PeftModel.from_pretrained(base(args.cpu), str(args.adapter))
print(
    dump(
        next(
            predict(
                model, tokenizer(), [dict(id="demo", text=args.text)], 1, use_schema
            )
        )
    )
)
