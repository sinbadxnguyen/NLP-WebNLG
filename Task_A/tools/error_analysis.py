"""Error analysis over prediction files of several runs.

    python tools/error_analysis.py kaggle_results/base/partA/runs/base/predictions/test_beam1.jsonl \
        kaggle_results/copy/partA/runs/copy/predictions/test_beam1.jsonl ...
"""
from __future__ import annotations

import collections
import json
import os
import sys

UNSEEN = {"Film", "MusicalWork", "Scientist"}


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def f1(tp, np_, ng):
    p = tp / np_ if np_ else 0
    r = tp / ng if ng else 0
    return 2 * p * r / (p + r) if p + r else 0


def analyse(name, R):
    print(f"\n================ {name}  ({len(R)} texts)")
    groups = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
    ent = collections.defaultdict(lambda: [0, 0, 0, 0])  # subj_ok, obj_ok, rel_ok, n_gold
    in_text = collections.defaultdict(lambda: [0, 0])     # predicted entity strings found in source text
    for r in R:
        g = {tuple(t) for t in r["gold"]}
        p = {tuple(t) for t in r["pred"]}
        key = "unseen-domain" if r["category"] in UNSEEN else "seen-domain"
        a = groups[key]
        a[0] += len(g & p); a[1] += len(p); a[2] += len(g); a[3] += 1; a[4] += int(not r["parse_ok"])
        ps = {t[0] for t in p}; po = {t[2] for t in p}; pr = {t[1] for t in p}
        for s, rel, o in g:
            e = ent[key]
            e[0] += s in ps; e[1] += o in po; e[2] += rel in pr; e[3] += 1
        txt = r["text"].lower()
        for s, rel, o in p:
            for x in (s, o):
                surf = x.replace("_", " ").strip('"').lower()
                in_text[key][0] += surf in txt
                in_text[key][1] += 1
    for key in ("seen-domain", "unseen-domain"):
        tp, np_, ng, n, bad = groups[key]
        s_ok, o_ok, r_ok, n_g = ent[key]
        it, nt = in_text[key]
        print(f"  {key:14s} texts={n:4d}  F1={f1(tp, np_, ng):.3f}  parse_err={bad / n:.1%}  "
              f"subj_recall={s_ok / n_g:.2f} obj_recall={o_ok / n_g:.2f} rel_recall={r_ok / n_g:.2f}  "
              f"pred_entities_found_in_text={it / max(nt, 1):.1%}")
    bad = [r for r in R if not r["parse_ok"]]
    kinds = collections.Counter()
    for r in bad:
        raw = r["raw_output"]
        if not raw.strip():
            kinds["empty"] += 1
        elif len(raw) > 600:
            kinds["very long / repetition"] += 1
        elif not raw.startswith("<S>"):
            kinds["no leading <S>"] += 1
        else:
            kinds["incomplete or empty field"] += 1
    print("  parse-error kinds:", dict(kinds))
    for r in bad[:2]:
        print("   RAW:", r["raw_output"][:220])
    return {r["id"]: r for r in R}


def main():
    runs = {os.path.normpath(p).split(os.sep)[-3]: analyse(os.path.normpath(p).split(os.sep)[-3], load(p))
            for p in sys.argv[1:]}
    names = list(runs)
    ids = [i for i in runs[names[0]] if runs[names[0]][i]["category"] in UNSEEN][:4]
    print("\n================ unseen-domain examples")
    for i in ids:
        r0 = runs[names[0]][i]
        print("TEXT:", r0["text"][:200])
        print("  GOLD    :", r0["gold"][:3])
        for n in names:
            print(f"  {n:8s}:", runs[n][i]["pred"][:3])


if __name__ == "__main__":
    main()
