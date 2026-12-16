"""Control the run budget. CUDA_VISIBLE_DEVICES is set by the parent before torch imports."""

import os
import time
from importlib.metadata import version
from pathlib import Path

import torch
from model_b import LIMIT, MODEL, REV, SYSTEM
from webnlg import dump

RUNS = Path("runs")
CACHE = Path(os.getenv("B_CACHE", "/tmp/b4-cache"))
DEVICE = torch.device("cuda:0")
PAUSE = 75


def due():
    return (
        time.time() >= float(os.getenv("B_DEADLINE", "inf"))
        or (CACHE / "STOP").exists()
    )


def check_time():
    if due():
        print("PAUSED · giữ nguyên runs để tiếp tục ở phiên sau.", flush=True)
        raise SystemExit(PAUSE)


def info():
    return dict(
        model=MODEL,
        revision=REV,
        seed=42,
        prompt=SYSTEM,
        limit=LIMIT,
        max_new_tokens=384,
        gpu=torch.cuda.get_device_name(0),
        gpu_index=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        cuda=torch.version.cuda,
        versions={
            p: version(p)
            for p in (
                "torch",
                "transformers",
                "bitsandbytes",
                "peft",
                "accelerate",
                "lm-format-enforcer",
            )
        },
    )


def timed(out, action, fn):
    out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    status = "error"
    try:
        check_time()
        fn()
        status = "ok"
    except SystemExit as ex:
        if ex.code == PAUSE:
            status = "paused"
        raise
    finally:
        row = dict(
            **info(),
            action=action,
            status=status,
            seconds=time.monotonic() - start,
            peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 3),
        )
        with (out / "sessions.jsonl").open("a", encoding="utf8") as f:
            print(dump(row), file=f)
        print(
            action,
            status,
            round(row["seconds"], 1),
            "s · peak",
            row["peak_GiB"],
            "GiB",
            flush=True,
        )
