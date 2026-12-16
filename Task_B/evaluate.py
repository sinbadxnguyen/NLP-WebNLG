"""Resumable validation and one held-out test of the selected method."""

import shutil
import sys

import torch
from core import RUNS, check_time, timed
from model_b import base, predict, tokenizer
from peft import PeftModel
from transformers import set_seed
from webnlg import digest, dump, lines, load_split, read, save_lines, score, write


def infer(rows, folder, split, weights, constrained):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (split + ".jsonl")
    if path.exists():
        predictions = lines(path)
        if [p["id"] for p in predictions] != [r["id"] for r in rows]:
            raise ValueError("Prediction IDs mismatch")
        return predictions
    # Short prompts often lead to short outputs. Restore GEM order on export.
    order = sorted(rows, key=lambda r: len(r["text"]))
    partial = path.with_suffix(".partial")
    if partial.exists():
        with partial.open("rb+") as stream:
            stream.truncate(stream.read().rfind(b"\n") + 1)
    preds = lines(partial) if partial.exists() else []
    if [p["id"] for p in preds] != [r["id"] for r in order[: len(preds)]]:
        raise ValueError("Invalid prediction prefix")
    if len(preds) < len(rows):
        check_time()
        tok = tokenizer()
        model = base()
        if weights is not None:
            model = PeftModel.from_pretrained(model, str(weights))
        model.eval()
        batch = read(RUNS / "plan.json")["gen_batch"]
        if constrained:
            batch = min(8, batch)
        print(
            folder,
            split,
            "resume",
            len(preds),
            "/",
            len(rows),
            "batch",
            batch,
            flush=True,
        )
        with partial.open("a", encoding="utf8", newline="\n") as stream:
            while len(preds) < len(order):
                check_time()
                group = order[len(preds) : len(preds) + batch]
                try:
                    chunk = list(predict(model, tok, group, batch, constrained))
                except torch.cuda.OutOfMemoryError:
                    if batch == 1:
                        raise
                    batch //= 2
                    print("Retry with generation batch", batch, flush=True)
                    torch.cuda.empty_cache()
                    continue
                assert [p["id"] for p in chunk] == [r["id"] for r in group]
                for pred in chunk:
                    print(dump(pred), file=stream)
                stream.flush()
                preds.extend(chunk)
                if len(preds) // 100 != (len(preds) - len(chunk)) // 100:
                    print(folder, split, len(preds), "/", len(rows), flush=True)
        del model
        torch.cuda.empty_cache()
    by_id = {p["id"]: p for p in preds}
    ordered = [by_id[r["id"]] for r in rows]
    save_lines(path, ordered)
    partial.unlink(missing_ok=True)
    return ordered


def evaluate(mode, split):
    set_seed(42)
    out = RUNS / mode
    rows = load_split(split)
    if mode in ("B1", "B2") and split == "validation":
        info = read(out / "trained.json")
        candidates = []
        for epoch in range(1, info["epochs"] + 1):
            snapshot = out / f"epoch-{epoch}"
            assert (snapshot / "READY").exists()
            pred = infer(rows, snapshot, split, snapshot, False)
            metrics = score(rows, pred)
            write(snapshot / "metrics.json", metrics)
            print(mode, epoch, metrics, flush=True)
            candidates.append((metrics["micro_f1"], snapshot, epoch))
        _, best, epoch = max(candidates, key=lambda x: x[0])
        adapter = out / "adapter"
        adapter.mkdir(exist_ok=True)
        for n in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(best / n, adapter / n)
        tokenizer().save_pretrained(adapter)
        preds = lines(best / "validation.jsonl")
        save_lines(out / "validation.jsonl", preds)
        write(
            out / "best.json",
            dict(
                epoch=epoch,
                metrics=read(best / "metrics.json"),
                sha256=digest(adapter / "adapter_model.safetensors"),
            ),
        )
    else:
        source = RUNS / ("B2" if mode == "B3" else mode)
        weights = None if mode == "B0" else source / "adapter"
        if (
            weights
            and digest(weights / "adapter_model.safetensors")
            != read(source / "best.json")["sha256"]
        ):
            raise ValueError("Adapter mismatch")
        preds = infer(rows, out, split, weights, mode == "B3")
    errors = []
    results = score(rows, preds, errors)
    save_lines(out / (split + "_errors.jsonl"), errors)
    if split == "test":
        save_lines(RUNS / "B_for_C.jsonl", preds)
    write(out / (split + "_metrics.json"), results)
    print(mode, split, results, flush=True)


def main(arg):
    if arg == "final":
        results = {
            m: read(RUNS / m / "validation_metrics.json")
            for m in ("B0", "B1", "B2", "B3")
        }
        mode = max(("B1", "B2", "B3"), key=lambda m: results[m]["micro_f1"])
        print("Selected by validation micro F1:", mode, flush=True)
        record = dict(winner=mode, validation=results)
        path = RUNS / "selection.json"
        if path.exists() and read(path) != record:
            raise ValueError("Validation changed after selection")
        write(path, record)
        split = "test"
    else:
        assert arg in ("B0", "B1", "B2", "B3")
        mode = arg
        split = "validation"
    timed(RUNS / mode, split, lambda: evaluate(mode, split))


if __name__ == "__main__":
    main(sys.argv[1])
