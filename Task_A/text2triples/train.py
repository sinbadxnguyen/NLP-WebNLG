"""Train the from-scratch Transformer on WebNLG text -> triples (task A4).

Example (Transformer-base baseline):
    python -m text2triples.train --out runs/base --epochs 40

Smoke test on CPU (tiny model, 200 examples):
    python -m text2triples.train --out runs/smoke --limit_train 200 --limit_val 50 \
        --d_model 64 --n_heads 4 --d_ff 128 --n_layers 2 --epochs 2 --batch_size 16

Outputs in --out:
    tokenizer/           tokenizer.json, special_tokens.json, vocab.txt
    best.pt / last.pt    checkpoints (best = selected on validation)
    train_log.csv        step-level loss / lr
    epoch_log.csv        epoch-level train loss, val loss, val micro-F1, time
    run_info.json        args, seed, #params, hardware, max lengths, timing, best epoch
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .augment import EntityAugmenter, augment_split
from .data import BucketBatchSampler, TripleDataset, load_examples, make_collate
from .generate import generate_records
from .metrics import score, short
from .model import Transformer, TransformerConfig
from .tokenizer import Text2TripleTokenizer, build_tokenizer
from .utils import NoamSchedule, fmt_time, hardware_info, set_seed


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="JSON file with any of the options below")
    ap.add_argument("--out", default="runs/base")
    ap.add_argument("--data_dir", default=None, help="member C's {split}.jsonl folder (optional)")
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--seed", type=int, default=42)
    # tokenizer / lengths
    ap.add_argument("--vocab_size", type=int, default=16000)
    ap.add_argument("--max_src_len", type=int, default=256)
    ap.add_argument("--max_tgt_len", type=int, default=256)
    # model (Transformer-base defaults)
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--d_ff", type=int, default=2048)
    ap.add_argument("--n_layers", type=int, default=6, help="encoder AND decoder layers")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--no_tie", action="store_true", help="do not tie embeddings / output projection")
    ap.add_argument("--norm_first", action="store_true", help="Pre-LN instead of post-LN (improvement)")
    ap.add_argument("--copy", action="store_true", help="pointer-generator copy head (improvement)")
    ap.add_argument("--augment", type=float, default=0.0,
                    help="fraction of training texts that also get an entity-substituted copy each epoch (0=off)")
    ap.add_argument("--aug_p_entity", type=float, default=0.7, help="prob. of replacing each eligible entity")
    ap.add_argument("--val_aug", action="store_true",
                    help="also score an entity-substituted validation copy; select on the mean F1")
    ap.add_argument("--split_underscore", action="store_true",
                    help="write '_' in entity names as a <U> token so they tokenise like the text (improvement)")
    # optimisation
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=4000)
    ap.add_argument("--lr_factor", type=float, default=1.0)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--amp", choices=["auto", "fp16", "bf16", "off"], default="auto")
    ap.add_argument("--num_workers", type=int, default=0)
    # validation / selection
    ap.add_argument("--select_by", choices=["f1", "loss"], default="f1")
    ap.add_argument("--eval_gen_every", type=int, default=1, help="greedy-decode validation every N epochs")
    ap.add_argument("--eval_gen_start", type=int, default=3, help="first epoch with decoding eval")
    ap.add_argument("--max_gen_len", type=int, default=256)
    ap.add_argument("--patience", type=int, default=8, help="early stop after N evals without improvement (0=off)")
    ap.add_argument("--log_every", type=int, default=50)
    # debugging
    ap.add_argument("--limit_train", type=int, default=0)
    ap.add_argument("--limit_val", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    args = ap.parse_args(argv)
    if args.config:
        with open(args.config, encoding="utf-8") as f:
            cfg = json.load(f)
        ap.set_defaults(**cfg)
        args = ap.parse_args(argv)
    return args


def pick_amp(mode: str, device):
    if device.type != "cuda" or mode == "off":
        return None
    # bf16 only on Ampere+ (T4 = sm_75 only emulates bf16, which is several times slower than fp16)
    if mode == "bf16" or (mode == "auto" and torch.cuda.get_device_capability()[0] >= 8):
        return torch.bfloat16
    return torch.float16


def compute_loss(logits, labels, pad_id, label_smoothing):
    """Token-level cross-entropy, padding positions ignored. Returns (loss_for_backprop, sum_nll, n_tokens)."""
    V = logits.size(-1)
    logits = logits.float().view(-1, V)
    labels = labels.view(-1)
    loss = F.cross_entropy(logits, labels, ignore_index=pad_id, label_smoothing=label_smoothing)
    with torch.no_grad():
        nll = F.cross_entropy(logits, labels, ignore_index=pad_id, reduction="sum")
        n = (labels != pad_id).sum()
    return loss, nll.item(), n.item()


@torch.no_grad()
def evaluate_loss(model, loader, device, pad_id, amp_dtype):
    model.eval()
    tot, n = 0.0, 0
    for batch in loader:
        src, dec_in, labels = (batch[k].to(device) for k in ("src", "dec_in", "labels"))
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(src, dec_in)
        _, s, c = compute_loss(logits, labels, pad_id, 0.0)
        tot += s
        n += c
    return tot / max(n, 1)


def main(argv=None):
    args = get_args(argv)
    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = pick_amp(args.amp, device)
    t_start = time.time()

    # ---------------- data + tokenizer (train split only) ---------------- #
    train_ex = load_examples("train", args.data_dir, args.cache_dir)
    val_ex = load_examples("validation", args.data_dir, args.cache_dir)
    if args.limit_train:
        train_ex = train_ex[: args.limit_train]
    if args.limit_val:
        val_ex = val_ex[: args.limit_val]
    tok_dir = os.path.join(args.out, "tokenizer")
    if os.path.exists(os.path.join(tok_dir, "tokenizer.json")):
        tok = Text2TripleTokenizer.load(tok_dir)
    else:
        tok = build_tokenizer(train_ex, args.vocab_size, tok_dir, args.split_underscore)
    print(f"[data] train={len(train_ex)} val={len(val_ex)} vocab={tok.vocab_size} special={tok.special_ids()}")

    collate = make_collate(tok.pad_id, tok.bos_id, tok.eos_id)
    augmenter = EntityAugmenter(train_ex, seed=args.seed) if (args.augment > 0 or args.val_aug) else None

    def make_train_loader(epoch: int):
        exs = train_ex
        if args.augment > 0:  # fresh entity substitutions every epoch
            augmenter.rng.seed(args.seed * 1000 + epoch)
            exs = augment_split(train_ex, augmenter, args.augment, args.aug_p_entity)
        ds = TripleDataset(exs, tok, args.max_src_len, args.max_tgt_len, args.split_underscore)
        smp = BucketBatchSampler([len(s) + len(t) for s, t in zip(ds.src, ds.tgt)],
                                 args.batch_size, shuffle=True, seed=args.seed)
        smp.set_epoch(epoch)
        return ds, DataLoader(ds, batch_sampler=smp, collate_fn=collate, num_workers=args.num_workers)

    train_ds, train_loader = make_train_loader(0)
    val_ds = TripleDataset(val_ex, tok, args.max_src_len, args.max_tgt_len, args.split_underscore)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    val_aug_ds = None
    if args.val_aug:  # fixed validation copy with substituted entities: proxy for unseen test entities
        augmenter.rng.seed(12345)
        va = [augmenter(e, 1.0) for e in val_ex]
        va = [e for e in va if e.id.endswith("#aug")]
        val_aug_ds = TripleDataset(va, tok, args.max_src_len, args.max_tgt_len, args.split_underscore)
        print(f"[data] augmented validation: {len(va)} texts")
    len_stats = {
        "train_src_len_max": max(map(len, train_ds.src)), "train_tgt_len_max": max(map(len, train_ds.tgt)) + 1,
        "train_src_truncated": train_ds.n_truncated_src, "train_tgt_truncated": train_ds.n_truncated_tgt,
    }
    print(f"[data] lengths {len_stats}")

    # ---------------- model ---------------- #
    cfg = TransformerConfig(vocab_size=tok.vocab_size, d_model=args.d_model, n_heads=args.n_heads,
                            d_ff=args.d_ff, n_enc_layers=args.n_layers, n_dec_layers=args.n_layers,
                            dropout=args.dropout, max_len=max(args.max_src_len, args.max_tgt_len, args.max_gen_len) + 2,
                            pad_id=tok.pad_id, tie_embeddings=not args.no_tie, norm_first=args.norm_first,
                            copy=args.copy)
    model = Transformer(cfg).to(device)
    n_params = model.num_parameters()
    print(f"[model] {n_params:,} trainable parameters | device={device} amp={amp_dtype}")

    opt = torch.optim.Adam(model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    sched = NoamSchedule(opt, args.d_model, args.warmup, args.lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    start_epoch, best, best_epoch, bad_evals = 1, None, 0, 0
    if args.resume and os.path.exists(os.path.join(args.out, "last.pt")):
        ck = torch.load(os.path.join(args.out, "last.pt"), map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_epoch, best, best_epoch, bad_evals = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["bad_evals"]
        print(f"[resume] from epoch {ck['epoch']}")

    step_f = open(os.path.join(args.out, "train_log.csv"), "a", newline="")
    step_w = csv.writer(step_f)
    ep_path = os.path.join(args.out, "epoch_log.csv")
    new_ep = not os.path.exists(ep_path) or start_epoch == 1
    ep_f = open(ep_path, "w" if new_ep else "a", newline="")
    ep_w = csv.writer(ep_f)
    if start_epoch == 1:
        step_f.seek(0)
        step_f.truncate()
        step_w.writerow(["step", "epoch", "lr", "train_loss"])
        ep_w.writerow(["epoch", "train_loss", "train_ppl", "val_loss", "val_ppl", "val_micro_f1",
                       "val_macro_f1", "val_exact", "val_parse_err", "val_aug_micro_f1", "n_train_examples",
                       "epoch_time_s", "elapsed_s"])

    def save(path, epoch):
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "config": cfg.to_dict(), "args": vars(args), "epoch": epoch, "best": best,
                    "best_epoch": best_epoch, "bad_evals": bad_evals}, path)

    # ---------------- training loop ---------------- #
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        if args.augment > 0 or epoch > 1:
            train_ds, train_loader = make_train_loader(epoch)
        model.train()
        tot_nll, tot_tok, running = 0.0, 0, []
        opt.zero_grad(set_to_none=True)
        for it, batch in enumerate(train_loader, 1):
            src, dec_in, labels = (batch[k].to(device) for k in ("src", "dec_in", "labels"))
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(src, dec_in)  # teacher forcing
            loss, nll, ntok = compute_loss(logits, labels, tok.pad_id, args.label_smoothing)
            scaler.scale(loss / args.grad_accum).backward()
            tot_nll += nll
            tot_tok += ntok
            running.append(loss.item())
            if it % args.grad_accum == 0 or it == len(train_loader):
                lr = sched.step()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if sched.step_num % args.log_every == 0:
                    step_w.writerow([sched.step_num, epoch, f"{lr:.3e}", f"{sum(running) / len(running):.4f}"])
                    step_f.flush()
                    running = []
        train_loss = tot_nll / max(tot_tok, 1)
        val_loss = evaluate_loss(model, val_loader, device, tok.pad_id, amp_dtype)

        m = None
        if epoch >= args.eval_gen_start and (epoch - args.eval_gen_start) % args.eval_gen_every == 0 \
                or epoch == args.epochs:
            recs = generate_records(model, val_ds, tok, device, args.max_gen_len, beam_size=1,
                                    batch_size=args.batch_size * 2, amp_dtype=amp_dtype)
            m = score(recs)
            if val_aug_ds is not None:
                m_aug = score(generate_records(model, val_aug_ds, tok, device, args.max_gen_len, beam_size=1,
                                               batch_size=args.batch_size * 2, amp_dtype=amp_dtype))
                m["val_aug_micro_f1"] = m_aug["micro_f1"]
        ep_time = time.time() - t0
        ep_w.writerow([epoch, f"{train_loss:.4f}", f"{math.exp(min(train_loss, 20)):.2f}", f"{val_loss:.4f}",
                       f"{math.exp(min(val_loss, 20)):.2f}",
                       *(["%.4f" % m[k] for k in ("micro_f1", "macro_f1", "exact_set_acc", "parse_error_rate")]
                         if m else ["", "", "", ""]),
                       "%.4f" % m["val_aug_micro_f1"] if m and "val_aug_micro_f1" in m else "",
                       len(train_ds), f"{ep_time:.1f}", f"{time.time() - t_start:.1f}"])
        ep_f.flush()
        print(f"[epoch {epoch:3d}] train_nll={train_loss:.4f} val_nll={val_loss:.4f} "
              f"{short(m) if m else ''} "
              f"{'valAugF1=%.4f ' % m['val_aug_micro_f1'] if m and 'val_aug_micro_f1' in m else ''}"
              f"lr={sched.lr():.2e} ({ep_time:.0f}s)")

        # selection on validation (with --val_aug: mean of original and entity-substituted validation F1)
        if args.select_by == "f1":
            cur = None if m is None else (
                (m["micro_f1"] + m["val_aug_micro_f1"]) / 2 if "val_aug_micro_f1" in m else m["micro_f1"])
        else:
            cur = -val_loss
        if cur is not None:
            if best is None or cur > best:
                best, best_epoch, bad_evals = cur, epoch, 0
                save(os.path.join(args.out, "best.pt"), epoch)
                print(f"           new best ({args.select_by}) -> saved best.pt")
            else:
                bad_evals += 1
        save(os.path.join(args.out, "last.pt"), epoch)
        if args.patience and bad_evals >= args.patience:
            print(f"[early stop] no improvement for {bad_evals} evaluations")
            break

    step_f.close()
    ep_f.close()
    total = time.time() - t_start
    info = {"args": vars(args), "model_config": cfg.to_dict(), "n_parameters": n_params,
            "seed": args.seed, "hardware": hardware_info(), "amp": str(amp_dtype), **len_stats,
            "n_train": len(train_ex), "n_val": len(val_ex), "special_tokens": tok.special_ids(),
            "best_epoch": best_epoch, f"best_val_{args.select_by}": best,
            "decoding_during_selection": "greedy", "max_gen_len": args.max_gen_len,
            "total_time": fmt_time(total), "total_time_s": round(total, 1)}
    with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"[done] best epoch {best_epoch} ({args.select_by}={best}) total time {fmt_time(total)}")


if __name__ == "__main__":
    main()
