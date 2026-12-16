"""Single-GPU QLoRA. A process owns exactly one branch and one GPU."""

import math
import random
import shutil
import sys
import time

import torch
import torch.nn.functional as F
from core import CACHE, DEVICE, RUNS, check_time, due, info, timed
from model_b import base, tokenizer, trainable
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import get_cosine_schedule_with_warmup, set_seed
from webnlg import digest, lines, read, write

EFFECTIVE = 16


def batches(rows, epoch):
    # Random windows, then group by sequence length to reduce right padding.
    r = random.Random(42 + epoch)
    order = list(range(len(rows)))
    r.shuffle(order)
    groups = []
    for pos in range(0, len(order), 2048):
        window = sorted(order[pos : pos + 2048], key=lambda i: len(rows[i][0]))
        groups.extend(
            window[k : k + EFFECTIVE] for k in range(0, len(window), EFFECTIVE)
        )
    r.shuffle(groups)
    return groups


def pack(samples, pad, device):
    width = math.ceil(max(len(x) for x, _ in samples) / 8) * 8
    ids = []
    mask = []
    positions = []
    targets = []
    for i, (seq, n) in enumerate(samples):
        ids.append(seq + [pad] * (width - len(seq)))
        mask.append([1] * len(seq) + [0] * (width - len(seq)))
        # Hidden state t predicts token t+1. Include the first answer token and EOS.
        positions.extend(range(i * width + n - 1, i * width + len(seq) - 1))
        targets.extend(seq[n:])
    return tuple(
        torch.tensor(a, device=device, dtype=torch.long)
        for a in (ids, mask, positions, targets)
    )


def answer_loss(model, packed):
    ids, mask, positions, targets = packed
    qwen = model.get_base_model()
    # LoRA layers live in qwen.model. Only project the supervised hidden states
    # into the 151k-token vocabulary, omitting prompt and padding logits.
    hidden = qwen.model(
        # Causal attention and right padding keep future padding out of every scored position.
        input_ids=ids, attention_mask=None, use_cache=False, return_dict=True
    ).last_hidden_state
    selected = hidden.flatten(0, 1).index_select(0, positions)
    logits = qwen.lm_head(selected)
    return F.cross_entropy(logits.float(), targets, reduction="sum")


def update(model, opt, scale, dtype, rows, idx, batch, pad):
    total = sum(len(rows[i][0]) - rows[i][1] for i in idx)
    # Bound padded tokens per pass. Short examples share a larger microbatch.
    width = max(len(rows[i][0]) for i in idx)
    while batch > 1 and width * batch > 1536:
        batch //= 2
    for attempt in range(10):
        opt.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=DEVICE)
        for j in range(0, len(idx), batch):
            x = pack([rows[i] for i in idx[j : j + batch]], pad, DEVICE)
            with torch.autocast(
                device_type=DEVICE.type, dtype=dtype, enabled=DEVICE.type == "cuda"
            ):
                loss = answer_loss(model, x) / total
            scale.scale(loss).backward()
            loss_sum += loss.detach()
        scale.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        if not scale.is_enabled() and not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite gradient")
        prev = scale.get_scale()
        scale.step(opt)
        scale.update()
        if scale.get_scale() >= prev:
            value = loss_sum.item()
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite loss")
            return value
        print(
            "FP16 overflow, retry step with loss scale", scale.get_scale(), flush=True
        )
    raise FloatingPointError("Repeated overflow. Check learning rate and precision.")


def save_step(out, model, opt, sched, scale, step, history):
    tmp = out / "pending"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    model.save_pretrained(tmp, safe_serialization=True, save_embedding_layers=False)
    torch.save(
        dict(
            optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),
            scaler=scale.state_dict(),
            cpu=torch.get_rng_state(),
            gpu=torch.cuda.get_rng_state() if DEVICE.type == "cuda" else None,
        ),
        tmp / "state.pt",
    )
    write(tmp / "progress.json", dict(step=step, history=history))
    files = (
        "adapter_config.json",
        "adapter_model.safetensors",
        "state.pt",
        "progress.json",
    )
    write(tmp / "READY", {n: digest(tmp / n) for n in files})
    dest = out / f"checkpoint-{step}"
    if dest.exists():
        # A corrupt latest checkpoint can be rebuilt after fallback to the previous one.
        if dest.parent != out or not dest.name.startswith("checkpoint-"):
            raise ValueError("Unexpected checkpoint path")
        shutil.move(
            str(dest), str(CACHE / f"invalid-{out.name}-{step}-{time.time_ns()}")
        )
    tmp.rename(dest)
    print("READY", dest, flush=True)
    existing = sorted(out.glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[1]))
    for old in existing[:-2]:
        shutil.rmtree(old)


def resume(out, model, opt, sched, scale):
    options = sorted(
        out.glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[1]), reverse=True
    )
    for folder in options:
        try:
            hashes = read(folder / "READY")
            names = (
                "adapter_config.json",
                "adapter_model.safetensors",
                "state.pt",
                "progress.json",
            )
            if any(digest(folder / n) != hashes[n] for n in names):
                raise ValueError("Checksum")
            state = read(folder / "progress.json")
            if folder.name != f"checkpoint-{state['step']}":
                raise ValueError("Step")
        except (OSError, KeyError, ValueError):
            print("Skip incomplete checkpoint", folder)
            continue
        print("RESUME", folder, flush=True)
        result = set_peft_model_state_dict(
            model, load_file(str(folder / "adapter_model.safetensors"))
        )
        if result.unexpected_keys or any("lora_" in k for k in result.missing_keys):
            raise RuntimeError("Adapter keys do not match")
        ck = torch.load(folder / "state.pt", map_location="cpu", weights_only=True)
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scale.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["cpu"])
        if DEVICE.type == "cuda":
            torch.cuda.set_rng_state(ck["gpu"])
        return state["step"], state["history"]
    if options:
        raise RuntimeError("No usable checkpoint. Restore a complete v5 archive.")
    return 0, []


def run(mode, cfg, probe=False):
    set_seed(42)
    out = RUNS / mode
    batch = cfg["batch"]
    gc = cfg["gc"]
    epochs = cfg["epochs"]
    assert batch in (1, 2, 4, 8) and epochs in (1, 2, 3)
    if not probe and (out / "trained.json").exists():
        print("Already trained", mode)
        return
    data = lines(CACHE / "train.jsonl")
    key = "B1" if probe else mode
    rows = [(r["prefix"] + r[key], len(r["prefix"])) for r in data]
    del data
    if len(rows) != 35426:
        raise ValueError("Unexpected train split")
    tok = tokenizer()
    model = trainable(base(), checkpoint=gc)
    model.train()
    n_trainable, n_all = model.get_nb_trainable_parameters()
    print(
        mode,
        info()["gpu"],
        "batch",
        batch,
        "GC",
        gc,
        "LoRA",
        n_trainable,
        "/",
        n_all,
        flush=True,
    )
    steps = math.ceil(len(rows) / EFFECTIVE)
    total = epochs * steps
    use_cuda = DEVICE.type == "cuda"
    dtype = (
        torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    )
    scale = torch.amp.GradScaler(
        "cuda", enabled=use_cuda and dtype == torch.float16, init_scale=1024
    )
    params = [p for p in model.parameters() if p.requires_grad]
    for param in params:
        if param.dtype != torch.float32:
            param.data = param.data.float()
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0, fused=use_cuda)
    scheduler = get_cosine_schedule_with_warmup(opt, math.ceil(0.05 * total), total)
    if probe:
        # Worst lengths, then three fixed groups of samples per candidate.
        long = sorted(range(len(rows)), key=lambda i: len(rows[i][0]), reverse=True)[
            :16
        ]
        lots = batches(rows, 0)
        # Exercise the largest allowed microbatch near its token limit as well.
        boundary = sorted((i for i in range(len(rows)) if len(rows[i][0]) * batch <= 1536),
                          key=lambda i: len(rows[i][0]), reverse=True)[:16]
        # A complete non-training validation of the label mask on two examples.
        model.eval()
        with (
            torch.no_grad(),
            torch.autocast(device_type=DEVICE.type, dtype=dtype, enabled=use_cuda),
        ):
            packed = pack([rows[i] for i in lots[1][:2]], tok.pad_token_id, DEVICE)
            ids, mask, pos, targets = packed
            labels = torch.full_like(ids, -100)
            labels.view(-1)[pos + 1] = targets
            ref = model(
                input_ids=ids, attention_mask=mask, labels=labels, use_cache=False
            ).loss
            fast = answer_loss(model, packed) / targets.numel()
            torch.testing.assert_close(fast.float(), ref.float(), rtol=0.01, atol=0.02)
        print("Mask and shifted loss OK", round(float(fast), 5), flush=True)
        model.train()
        update(model, opt, scale, dtype, rows, long, batch, tok.pad_token_id)
        if len(boundary) == EFFECTIVE:
            update(model, opt, scale, dtype, rows, boundary, batch, tok.pad_token_id)
        if use_cuda:
            torch.cuda.synchronize()
        start = time.monotonic()
        for idx in [lots[1], lots[2], lots[3]]:
            update(model, opt, scale, dtype, rows, idx, batch, tok.pad_token_id)
        if use_cuda:
            torch.cuda.synchronize()
        res = dict(
            batch=batch,
            gc=gc,
            sec_step=(time.monotonic() - start) / 3,
            peak_gib=torch.cuda.max_memory_reserved() / 2**30,
            capacity_gib=torch.cuda.get_device_properties(0).total_memory / 2**30
            if use_cuda
            else 0,
        )
        write(CACHE / "probe.json", res)
        print("PROBE", res, flush=True)
        return
    args = dict(
        per_device_train_batch_size=batch,
        gradient_accumulation_steps=EFFECTIVE // batch,
        num_train_epochs=epochs,
        gradient_checkpointing=gc,
        lr=2e-4,
        optim="AdamW fused",
        warmup=0.05,
        dtype=str(dtype),
        steps=total,
        rank=16,
        alpha=32,
        lora_dropout=0.05,
    )
    if not (out / "config.json").exists():
        write(
            out / "config.json",
            dict(
                **info(),
                args=args,
                trainable=[n_trainable, n_all],
                plan=read(RUNS / "plan.json"),
            ),
        )
    previous = read(out / "config.json")["args"]
    if previous != args:
        raise ValueError("Resume needs the original training settings and precision.")
    done, history = resume(out, model, opt, scheduler, scale)
    t0 = time.monotonic()
    initial = done
    for e in range(epochs):
        end = (e + 1) * steps
        snapshot = out / f"epoch-{e + 1}"
        if done < end:
            for j, idx in enumerate(batches(rows, e)):
                step = e * steps + j + 1
                if step <= done:
                    continue
                lr = opt.param_groups[0]["lr"]
                loss = update(
                    model, opt, scale, dtype, rows, idx, batch, tok.pad_token_id
                )
                scheduler.step()
                done = step
                history.append(
                    dict(step=step, epoch=e + (j + 1) / steps, loss=loss, lr=lr)
                )
                if step % 10 == 0 or step == initial + 1 or step == end:
                    sec = (time.monotonic() - t0) / (step - initial)
                    avg = sum(x["loss"] for x in history[-20:]) / len(history[-20:])
                    print(
                        f"{mode} {step}/{total} · loss {avg:.4f} · {sec:.2f}s/step · train ETA {(total - step) * sec / 3600:.2f}h",
                        flush=True,
                    )
                stopping = due()
                if step % 50 == 0 or step == end or stopping:
                    save_step(out, model, opt, scheduler, scale, step, history)
                if stopping and step < end:
                    check_time()
        if not (snapshot / "READY").exists():
            if done != end:
                raise ValueError("Missing earlier epoch snapshot")
            snapshot.mkdir(exist_ok=True)
            model.save_pretrained(
                snapshot, safe_serialization=True, save_embedding_layers=False
            )
            write(snapshot / "READY", dict(step=done))
        if done < total:
            check_time()
    assert done == total and len(history) == total
    write(out / "history.json", dict(log_history=history))
    write(out / "trained.json", dict(step=done, epochs=epochs))
    print("TRAINED", mode, done)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "probe":
        try:
            run(
                mode,
                dict(epochs=1, batch=int(sys.argv[2]), gc=bool(int(sys.argv[3]))),
                True,
            )
        except torch.cuda.OutOfMemoryError:
            print("OOM during probe", sys.argv[2:])
            sys.exit(76)
    else:
        assert mode in ("B1", "B2")
        timed(RUNS / mode, "train", lambda: run(mode, read(RUNS / "plan.json")))
