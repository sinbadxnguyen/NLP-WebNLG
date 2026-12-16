"""Run the V5 B2 adapter on WebNLG English. Run from Task_B."""
import argparse
import os
from pathlib import Path

import torch
from transformers import set_seed
import evaluate
from webnlg import DATA, digest, load_split, prepare, read, save_lines, score, write

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["test","validation","train","all"], default="test")
    parser.add_argument("--batch", type=int, default=4, choices=[1,2,4,8,16])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    os.chdir(Path(__file__).resolve().parent)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. Check your Python environment.")
    set_seed(42)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    adapter = Path("adapter")
    weights = digest(adapter/"adapter_model.safetensors")
    config = digest(adapter/"adapter_config.json")
    splits = ["test","validation","train"] if args.split == "all" else [args.split]
    if not (DATA/"stats.json").exists() or any(not (DATA/f"{s}.jsonl").exists() for s in splits):
        prepare()
    root = Path("runs/local_B2") / weights[:12]
    if args.limit:
        root = root / f"sample_{args.limit}"
    root.mkdir(parents=True, exist_ok=True)
    evaluate.RUNS = root
    write(root/"plan.json", {"gen_batch":args.batch})
    print("Output:", root.resolve(), flush=True)
    for split in splits:
        rows = load_split(split)[:args.limit]
        stamp = root/f"{split}_input.json"
        spec = dict(weights=weights,config=config,data=digest(DATA/f"{split}.jsonl"),
                    code=digest(Path("model_b.py")),count=len(rows))
        if stamp.exists() and read(stamp)!=spec:
            raise RuntimeError(f"Inputs changed. Rename {root} before restarting.")
        write(stamp,spec)
        print(f"B2 {split}: {len(rows)} examples",flush=True)
        predictions = evaluate.infer(rows,root,split,adapter,False)
        errors = []
        metrics = score(rows,predictions,errors)
        write(root/f"{split}_metrics.json",metrics)
        save_lines(root/f"{split}_errors.jsonl",errors)
        print(split, " | ".join(f"{key}: {metrics[key]:.2%}" for key in
              ("precision","recall","micro_f1","macro_f1","exact_set","parse_error")),flush=True)

if __name__ == "__main__":
    main()
