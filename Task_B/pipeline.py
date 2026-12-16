"""Kaggle worker scheduling and safe cross-session restart, stdlib-only parent."""

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from webnlg import digest, read, write

RUNS = Path("runs")
CACHE = Path(os.environ.get("B_CACHE", "/tmp/b4-cache"))
STOP = CACHE / "STOP"
DEADLINE = float(os.environ.get("B_DEADLINE", "inf"))
PAUSE = 75


class Paused(Exception):
    pass


def restore(path):
    if not path:
        return
    src = Path(path)
    if RUNS.exists():
        print(
            "Using current runs instead of replacing it. Start a clean session to switch inputs."
        )
        return
    tmp = CACHE / "restore"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    if src.is_dir():
        if src.name != "runs":
            raise ValueError("Select the runs directory itself")
        shutil.copytree(src, tmp / "runs")
    elif src.is_file():
        with zipfile.ZipFile(src) as z:
            if any(
                not n.startswith("runs/") or ".." in Path(n).parts or "\\" in n
                for n in z.namelist()
            ):
                raise ValueError("Unexpected archive path")
            z.extractall(tmp)
    else:
        raise FileNotFoundError(src)
    if not (tmp / "runs/plan.json").exists():
        raise ValueError("Expected B_resume.zip or runs from v5")
    shutil.move(str(tmp / "runs"), RUNS)
    print("Restored", src, flush=True)


def backup():
    if not (RUNS / "plan.json").is_file():
        return
    tmp = Path("B_resume.zip.tmp")
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True
    ) as z:
        for f in sorted(RUNS.rglob("*")):
            if not f.is_file() or "pending" in f.parts or f.suffix == ".tmp":
                continue
            z.write(f, f.as_posix())
    with zipfile.ZipFile(tmp) as archive:
        broken = archive.testzip()
        if broken:
            raise IOError("Backup CRC: " + broken)
    tmp.replace("B_resume.zip")
    print(
        "Saved B_resume.zip",
        round(Path("B_resume.zip").stat().st_size / 2**20),
        "MiB",
        flush=True,
    )


def command(gpu, *args, probe=False):
    if time.time() >= DEADLINE or STOP.exists():
        raise Paused()
    label = f"GPU {gpu} · {' '.join(map(str, args))}"
    print("▶", label, flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "-u", *map(str, args)]
    with subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    ) as proc:
        for line in proc.stdout:
            if line.strip():
                print(f"[{gpu}]", line.rstrip(), flush=True)
        code = proc.wait()
    if code == PAUSE:
        raise Paused()
    if probe and code == 76:
        return False
    if code:
        raise RuntimeError(f"{label} exited {code}. See logs above.")
    return True


def choose(gpu, epochs, manual, gen):
    identity = dict(
        version=5,
        epochs=epochs,
        gen_batch=gen,
        data=digest(Path("data/stats.json")),
        code={
            f: digest(Path(f))
            for f in [
                "webnlg.py",
                "model_b.py",
                "audit.py",
                "core.py",
                "train.py",
                "evaluate.py",
                "requirements.txt",
            ]
        },
    )
    path = RUNS / "plan.json"
    if path.exists():
        old = read(path)
        if any(old.get(k) != v for k, v in identity.items()) or (
            manual and old["batch"] != manual
        ):
            raise ValueError(
                "Restore the same v5 code, epochs and batch settings. New experiments need a fresh session."
            )
        print("Keep v5 plan:", old["batch"], "GC", old["gc"], flush=True)
        return old
    if any(RUNS.glob("B*")):
        raise RuntimeError("This runs folder is not from v5")
    trials = []
    options = (
        [(manual, False), (manual, True)]
        if manual
        else [(8, False), (4, False), (4, True), (2, True), (1, True)]
    )
    for i, (b, gc) in enumerate(options):
        if i >= 2 and trials:
            break
        if manual and trials:
            break
        probe = CACHE / "probe.json"
        probe.unlink(missing_ok=True)
        if not command(gpu, "train.py", "probe", b, int(gc), probe=True):
            continue
        res = read(probe)
        if res["capacity_gib"] - res["peak_gib"] < 1.0 and b > 1:
            print("Less than 1 GiB headroom, discarding", res, flush=True)
            continue
        trials.append(res)
    if not trials:
        raise RuntimeError("No safe batch. Retry AUTO with a free GPU.")
    best = min(trials, key=lambda t: t["sec_step"])
    plan = dict(**identity, batch=best["batch"], gc=best["gc"], trials=trials)
    write(path, plan)
    print(
        "PLAN",
        plan["batch"],
        "×",
        16 // plan["batch"],
        "epochs",
        epochs,
        "GC",
        plan["gc"],
        flush=True,
    )
    return plan


def jobs():
    # Only depend on completed outputs, so validation and B3 can resume independently.
    items = {}
    for mode in ("B1", "B2"):
        if not (RUNS / mode / "trained.json").exists():
            items["train " + mode] = ("train.py", mode)
        elif not (RUNS / mode / "validation_metrics.json").exists():
            items["val " + mode] = ("evaluate.py", mode)
    if (RUNS / "B2/validation_metrics.json").exists() and not (
        RUNS / "B3/validation_metrics.json"
    ).exists():
        items["val B3"] = ("evaluate.py", "B3")
    if not (RUNS / "B0/validation_metrics.json").exists():
        items["val B0"] = ("evaluate.py", "B0")
    return items


def schedule(gpus):
    running = {}
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        try:
            while True:
                pending = jobs()
                for gpu in gpus:
                    if any(g == gpu for g, _ in running.values()):
                        continue
                    name = next(
                        (
                            n
                            for n in pending
                            if all(n != busy for _, busy in running.values())
                        ),
                        None,
                    )
                    if name:
                        fut = pool.submit(command, gpu, *pending[name])
                        running[fut] = (gpu, name)
                if not running:
                    break
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for f in done:
                    running.pop(f)
                    f.result()
        except BaseException:
            STOP.touch()
            for f in running:
                try:
                    f.result()
                except Paused:
                    pass
            raise
    assert not jobs()


def progress(status, message=""):
    stages = {}
    for mode in ("B0", "B1", "B2", "B3"):
        folder = RUNS / mode
        item = {}
        for split in ("validation", "test"):
            f = folder / (split + "_metrics.json")
            if f.is_file():
                item[split + "_f1"] = read(f)["micro_f1"]
        if mode in ("B1", "B2"):
            item["trained"] = (folder / "trained.json").exists()
            item["step"] = max(
                [
                    int(p.parent.name.split("-")[1])
                    for p in folder.glob("checkpoint-*/READY")
                ]
                + [0]
            )
        for p in folder.rglob("*.partial"):
            with p.open("rb") as f:
                item[str(p)] = sum(1 for line in f if line.endswith(b"\n"))
        stages[mode] = item
    obj = dict(status=status, message=message, stages=stages)
    print(json.dumps(obj, ensure_ascii=False, indent=2), flush=True)
    write(Path("STATUS.json"), obj)


def execute(gpus, epochs, manual, gen, only_probe=False):
    CACHE.mkdir(exist_ok=True, parents=True)
    # Parent clears the stop marker before starting.
    RUNS.mkdir(exist_ok=True)
    choose(gpus[0], epochs, manual, gen)
    if only_probe:
        return "BENCHMARK"
    schedule(gpus)
    if (
        not (RUNS / "B_for_C.jsonl").is_file()
        or not (RUNS / "selection.json").exists()
        or not (
            RUNS / read(RUNS / "selection.json")["winner"] / "test_metrics.json"
        ).exists()
    ):
        command(gpus[0], "evaluate.py", "final")
    command(gpus[0], "report.py")
    return "COMPLETE"


def main():
    cfg = read(Path("settings.json"))
    CACHE.mkdir(exist_ok=True, parents=True)
    restore(cfg["restore"])
    try:
        status = execute(
            cfg["gpus"], cfg["epochs"], cfg["manual"], cfg["gen"], cfg["only_probe"]
        )
        message = ""
    except Paused:
        status = "PAUSED"
        message = "Đã dừng theo ngân sách giờ. Gắn Output phiên này vào phiên mới và đặt RESTORE."
    except Exception as ex:
        traceback.print_exc()
        status = "ERROR"
        message = str(ex)
        if not (RUNS / "plan.json").exists():
            raise
        # Return normally so a committed notebook can publish its usable partial checkpoints.
        print(
            "ERROR · CAUTION: check STATUS.json and Logs before restarting.", flush=True
        )
    backup()
    progress(status, message)


if __name__ == "__main__":
    main()
