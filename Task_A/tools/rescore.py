"""Re-score every downloaded Kaggle run with the group rule and build the summary tables.

    python tools/rescore.py                       # reads kaggle_results/<run>/partA/runs/<run>/
    python tools/rescore.py --runs base uscore copy aug_uscore aug_copy

For each run and each <split>_beam<k>.jsonl it
  * scores STRICT (malformed output = empty prediction, the group rule) and LENIENT,
  * writes <split>_beam<k>_for_C.jsonl (Task B's schema, see text2triples/export.py),
  * re-scores that file with Task B's own scorer (../Task_B/webnlg.py) and checks that
    micro P/R/F1, macro F1, exact-set and parse-error rate are identical,
then writes results/summary.md and results/summary.csv.
"""
from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from text2triples.export import to_c_record  # noqa: E402
from text2triples.metrics import score  # noqa: E402

DESCRIPTIONS = {
    "base": "Transformer-base baseline",
    "uscore": "+ <U> entity format",
    "copy": "+ <U> + copy head",
    "aug_uscore": "+ <U> + entity augmentation",
    "aug_copy": "+ <U> + copy head + entity augmentation",
}


def load_b_scorer():
    path = os.path.join(ROOT, "..", "Task_B", "webnlg.py")
    if not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location("task_b_webnlg", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.score


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "kaggle_results"))
    ap.add_argument("--runs", nargs="*", default=list(DESCRIPTIONS))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()
    b_score = load_b_scorer()
    rows = []
    for run in args.runs:
        pred_dir = os.path.join(args.results, run, "partA", "runs", run, "predictions")
        if not os.path.isdir(pred_dir):
            print(f"[skip] {run}: no predictions in {pred_dir}")
            continue
        info_path = os.path.join(os.path.dirname(pred_dir), "run_info.json")
        info = json.load(open(info_path, encoding="utf-8")) if os.path.exists(info_path) else {}
        for path in sorted(glob.glob(os.path.join(pred_dir, "*_beam[0-9].jsonl"))):
            split, k = re.match(r"(.+)_beam(\d+)\.jsonl$", os.path.basename(path)).groups()
            recs = read(path)
            s, l = score(recs, strict=True), score(recs, strict=False)
            c_recs = [to_c_record(r) for r in recs]
            with open(path.replace(".jsonl", "_for_C.jsonl"), "w", encoding="utf-8", newline="\n") as f:
                for c in c_recs:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
            check = ""
            if b_score is not None:
                gold_rows = [{"id": r["id"], "text": r["text"], "triples": r["gold"]} for r in recs]
                b = b_score(gold_rows, c_recs)
                same = all(abs(b[x] - s[y]) < 1e-9 for x, y in (
                    ("precision", "micro_p"), ("recall", "micro_r"), ("micro_f1", "micro_f1"),
                    ("macro_f1", "macro_f1"), ("exact_set", "exact_set_acc"), ("parse_error", "parse_error_rate")))
                check = "same as Task_B scorer" if same else f"MISMATCH with Task_B scorer: {b}"
                if not same:
                    print(f"[!!] {run} {split} beam{k}: {check}")
            rows.append({"run": run, "setup": DESCRIPTIONS.get(run, run), "split": split, "beam": int(k),
                         "micro_p": s["micro_p"], "micro_r": s["micro_r"], "micro_f1": s["micro_f1"],
                         "macro_f1": s["macro_f1"], "exact_set": s["exact_set_acc"],
                         "parse_error": s["parse_error_rate"], "lenient_micro_f1": l["micro_f1"],
                         "best_epoch": info.get("best_epoch", ""), "train_time": info.get("total_time", ""),
                         "n_params": info.get("n_parameters", ""), "check": check,
                         "breakdown": s["breakdown"]})
            print(f"{run:11s} {split:15s} beam{k}  strict F1={s['micro_f1']:.4f}  lenient F1={l['micro_f1']:.4f}  {check}")

    os.makedirs(args.out, exist_ok=True)
    keys = ["run", "setup", "split", "beam", "micro_p", "micro_r", "micro_f1", "macro_f1", "exact_set",
            "parse_error", "lenient_micro_f1", "best_epoch", "train_time", "n_params"]
    with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([f"{r[k]:.4f}" if isinstance(r[k], float) else r[k] for k in keys])

    def table(split):
        out = ["| run | setup | beam | micro P | micro R | micro F1 | macro F1 | exact-set | parse err. |",
               "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["split"] == split:
                out.append(f"| {r['run']} | {r['setup']} | {r['beam']} | {r['micro_p']:.3f} | {r['micro_r']:.3f} | "
                           f"**{r['micro_f1']:.3f}** | {r['macro_f1']:.3f} | {r['exact_set']:.3f} | "
                           f"{100 * r['parse_error']:.1f}% |")
        return "\n".join(out)

    def breakdown(split, beam):
        sel = [r for r in rows if r["split"] == split and r["beam"] == beam]
        if not sel:
            return ""
        keys_b = sorted({k for r in sel for k in r["breakdown"] if k.startswith("size=")}) + \
            sorted({k for r in sel for k in r["breakdown"] if k.startswith("category=")})
        head = "| group | n | " + " | ".join(r["run"] for r in sel) + " |"
        out = [head, "|---|---|" + "---|" * len(sel)]
        for k in keys_b:
            n = next(r["breakdown"][k]["n_texts"] for r in sel if k in r["breakdown"])
            vals = " | ".join(f"{r['breakdown'][k]['f1']:.3f}" if k in r["breakdown"] else "" for r in sel)
            out.append(f"| {k.split('=', 1)[1]} | {n} | {vals} |")
        return "\n".join(out)

    md = ["# Part A - results summary (generated by tools/rescore.py)", "",
          "Scoring: full-triple match, duplicates counted once, order ignored; **strict** rule - a "
          "malformed output counts as an empty prediction (identical to Task_B/webnlg.py `score`, "
          "checked file by file).", "",
          "## Validation (1,667 texts; 99.2% of its triples also occur in train)", "", table("validation"), "",
          "## Entity-substituted validation (proxy for unseen entities)", "", table("validation_aug"), "",
          "## Test (1,779 texts; 36.6% of its triples occur in train; 3 unseen domains)", "", table("test"), "",
          "## Test micro-F1 by number of gold triples and by domain (greedy)", "", breakdown("test", 1), ""]
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("wrote", os.path.join(args.out, "summary.md"))


if __name__ == "__main__":
    main()
