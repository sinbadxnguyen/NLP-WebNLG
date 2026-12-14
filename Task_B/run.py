"""Run one part-B experiment per process so GPU memory is released between jobs."""

import argparse
import os

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("B_GPU", "0")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pathlib import Path
from importlib.metadata import version
import time
import shutil

import torch
from peft import PeftModel
from transformers import (
    TrainerCallback,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    set_seed,
)
from webnlg import DATA, digest, dump, lines, read, write, save_lines, load_split, score
from model_b import (
    MODEL,
    REV,
    LIMIT,
    SYSTEM,
    base,
    tokenizer,
    trainable,
    encode,
    predict,
)

RUNS = Path("runs")
MODES = ("B0", "B1", "B2", "B3")
FIELDS = ("precision", "recall", "micro_f1", "macro_f1", "exact_set", "parse_error")


def metadata():
    packages = [
        "torch",
        "transformers",
        "bitsandbytes",
        "peft",
        "accelerate",
        "lm-format-enforcer",
    ]
    return dict(
        model=MODEL,
        revision=REV,
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        versions={k: version(k) for k in packages},
        seed=42,
        prompt=SYSTEM,
        limit=LIMIT,
        max_new_tokens=384,
    )


def adapter(mode):
    return RUNS / ("B2" if mode == "B3" else mode) / "adapter"


def loss_plot(history, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    for key in ("loss", "eval_loss"):
        pts = [(r["step"], r[key]) for r in history if key in r]
        if pts:
            ax.plot(*zip(*pts), marker=".", label=key)
    ax.set(xlabel="Optimizer step", ylabel="Answer cross-entropy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def latest(out):
    candidates = []
    for folder in out.glob("checkpoint-*"):
        required = [
            "READY",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
            "trainer_state.json",
            "adapter_model.safetensors",
        ]
        if all((folder / f).is_file() for f in required):
            candidates.append(folder)
    return max(candidates, key=lambda x: int(x.name.split("-")[-1]), default=None)


def train(mode, tok, batch, gen_batch):
    out = RUNS / mode
    out.mkdir(parents=True, exist_ok=True)
    smoke = mode == "smoke"
    valid = load_split("validation")
    train_rows = load_split("train")
    if smoke:
        valid, train_rows = valid[:4], train_rows[:16]
    spec = dict(
        batch=batch,
        gen_batch=gen_batch,
        mode=mode,
        revision=REV,
        stats=digest(DATA / "stats.json"),
        source=[digest(Path(name)) for name in ("model_b.py", "run.py", "webnlg.py")],
    )
    if (out / "spec.json").exists() and read(out / "spec.json") != spec:
        raise ValueError("Config changed. Use a new runs directory.")
    if (out / "complete.json").exists() and (
        adapter(mode) / "adapter_model.safetensors"
    ).exists():
        print("Already finished", mode)
        return
    write(out / "spec.json", spec)
    resume = latest(out)
    data = [encode(tok, r, mode != "B1") for r in train_rows]
    val_data = [encode(tok, r, mode != "B1") for r in valid]
    model = trainable(base())
    model.print_trainable_parameters()
    bf16 = torch.cuda.is_bf16_supported()
    args = TrainingArguments(
        output_dir=str(out),
        seed=42,
        num_train_epochs=1 if smoke else 3,
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch,
        gradient_accumulation_steps=16 // batch,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=not bf16,
        bf16=bf16,
        logging_steps=1 if smoke else 20,
        eval_strategy="epoch",
        save_strategy="steps",
        save_steps=1 if smoke else 200,
        save_total_limit=2,
        report_to="none",
        prediction_loss_only=True,
        label_names=["labels"],
        remove_unused_columns=False,
        save_safetensors=True,
    )
    write(
        out / "config.json",
        dict(
            **metadata(),
            args=args.to_dict(),
            trainable=model.get_nb_trainable_parameters()[0],
        ),
    )

    # Keep a separate best snapshot. Frequent optimizer checkpoints rotate independently.
    class TripleTrainer(Trainer):
        def evaluate(self, *positional, **kwargs):
            metrics = super().evaluate(*positional, **kwargs)
            step = self.state.global_step
            preds = list(predict(self.model, tok, valid, gen_batch))
            result = score(valid, preds)
            metrics["eval_micro_f1"] = result["micro_f1"]
            self.log({"eval_micro_f1": result["micro_f1"]})
            record = dict(step=step, metrics=result, loss=metrics["eval_loss"])
            write(out / f"eval-{step}.json", record)
            best = out / "best.json"
            if (
                not best.exists()
                or result["micro_f1"] > read(best)["metrics"]["micro_f1"]
            ):
                folder = out / f"best-{step}"
                self.model.save_pretrained(folder)
                save_lines(folder / "validation.jsonl", preds)
                write(best, record)
                for old in out.glob("best-*"):
                    if old != folder and old.is_dir():
                        shutil.rmtree(old)
            return metrics

    class ReadyCheckpoint(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            folder = out / f"checkpoint-{state.global_step}"
            (folder / "READY").touch()
            print("Resumable checkpoint:", folder, flush=True)
            return control

    trainer = TripleTrainer(
        callbacks=[ReadyCheckpoint()],
        model=model,
        args=args,
        train_dataset=data,
        eval_dataset=val_data,
        data_collator=DataCollatorForSeq2Seq(tok, label_pad_token_id=-100),
    )
    if resume:
        print("Resuming", resume, flush=True)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if not (out / "best.json").exists():
        trainer.evaluate()
    best = read(out / "best.json")
    folder = out / f"best-{best['step']}"
    shutil.copytree(folder, adapter(mode), dirs_exist_ok=True)
    tok.save_pretrained(adapter(mode))
    trainer.state.save_to_json(str(out / "history.json"))
    loss_plot(trainer.state.log_history, out / "loss.png")
    shutil.copyfile(folder / "validation.jsonl", out / "validation.jsonl")
    write(out / "validation_metrics.json", best["metrics"])
    write(out / "complete.json", best)


def load_model(mode):
    model = base()
    if mode != "B0":
        model = PeftModel.from_pretrained(model, str(adapter(mode)))
    return model.eval()


def evaluate(mode, split, tok, gen_batch):
    out = RUNS / mode
    out.mkdir(parents=True, exist_ok=True)
    rows = load_split(split)
    pred_path = out / (split + ".jsonl")
    spec = dict(
        data=digest(DATA / (split + ".jsonl")),
        mode=mode,
        revision=REV,
        adapter=(
            None
            if mode == "B0"
            else digest(adapter(mode) / "adapter_model.safetensors")
        ),
        code=digest(Path("model_b.py")),
        batch=gen_batch,
    )
    stamp = out / (split + "_spec.json")
    if stamp.exists() and read(stamp) != spec:
        raise ValueError(
            "Changed weights or data. Archive previous predictions before retrying."
        )
    write(stamp, spec)
    if pred_path.exists():
        preds = lines(pred_path)
    else:
        partial = pred_path.with_suffix(".partial")
        if partial.exists():
            with partial.open("rb+") as f:
                f.truncate(f.read().rfind(b"\n") + 1)
        preds = lines(partial) if partial.exists() else []
        if [r["id"] for r in preds] != [r["id"] for r in rows[: len(preds)]]:
            raise ValueError("Partial output has different IDs.")
        model = load_model(mode)
        with partial.open("a", encoding="utf8", newline="\n") as f:
            for p in predict(model, tok, rows[len(preds) :], gen_batch, mode == "B3"):
                print(dump(p), file=f, flush=True)
                preds.append(p)
                if len(preds) % 100 == 0:
                    print(mode, split, len(preds), "/", len(rows), flush=True)
        partial.replace(pred_path)
    errors = []
    metrics = score(rows, preds, errors)
    print(mode, split, metrics)
    write(out / (split + "_metrics.json"), metrics)
    save_lines(out / (split + "_errors.jsonl"), errors)


def choose():
    results = {m: read(RUNS / m / "validation_metrics.json") for m in MODES}
    winner = max(MODES[1:], key=lambda m: results[m]["micro_f1"])
    write(RUNS / "selection.json", dict(winner=winner, validation=results))
    print("Best fine-tuned model:", winner)
    return winner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "validate", "final", "demo"])
    parser.add_argument("mode", nargs="?", choices=(*MODES, "smoke"))
    parser.add_argument("--text")
    parser.add_argument("--batch", type=int, choices=[1, 2, 4, 8])
    opts = parser.parse_args()
    if opts.action == "train" and opts.mode not in ("smoke", "B1", "B2"):
        parser.error("Training modes: smoke, B1, B2")
    if opts.action == "validate" and opts.mode not in MODES:
        parser.error("Choose B0/B1/B2/B3")
    if opts.action == "demo" and not opts.text:
        parser.error("Provide --text")
    if not torch.cuda.is_available():
        raise RuntimeError("Enable NVIDIA GPU with CUDA.")
    set_seed(42)
    tok = tokenizer()
    large = torch.cuda.get_device_properties(0).total_memory >= 12 * 2**30
    batch = opts.batch or (2 if large else 1)
    gen_batch = 8 if large else 1
    mode = opts.mode
    if opts.action == "final":
        mode = choose()
    elif opts.action == "demo" and not mode:
        mode = read(RUNS / "selection.json")["winner"]
    out = RUNS / mode
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    try:
        if opts.action == "train":
            train(mode, tok, batch, gen_batch)
        elif opts.action == "demo":
            result = next(
                predict(
                    load_model(mode),
                    tok,
                    [dict(text=opts.text, id="demo")],
                    1,
                    mode == "B3",
                )
            )
            print(dump(result))
        else:
            split = "test" if opts.action == "final" else "validation"
            evaluate(mode, split, tok, gen_batch)
            if split == "test":
                shutil.copyfile(out / "test.jsonl", RUNS / "B_for_C.jsonl")
    finally:
        with (out / "sessions.jsonl").open("a", encoding="utf8") as f:
            print(
                dump(
                    dict(
                        **metadata(),
                        action=opts.action,
                        seconds=time.monotonic() - start,
                        peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
                    )
                ),
                file=f,
            )


if __name__ == "__main__":
    main()
