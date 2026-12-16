"""Pick correct / partly correct / wrong / malformed test predictions for the report.

    python tools/examples.py results/aug_uscore/predictions/test_beam3.jsonl --out results/examples.md
"""
import argparse, json, random

UNSEEN = {"Film", "MusicalWork", "Scientist"}


def fmt(triples):
    return "<br>".join(f"({s} \\| {p} \\| {o})" for s, p, o in triples) or "—"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_group", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.pred, encoding="utf-8")]
    for r in recs:
        g = {tuple(t) for t in r["gold"]}
        p = {tuple(t) for t in r["pred"]} if r["parse_ok"] else set()
        r["_tp"] = len(g & p)
        r["_g"], r["_p"] = g, p

    groups = [
        ("Fully correct (exact set, ≥2 triples)",
         [r for r in recs if r["parse_ok"] and r["_g"] == r["_p"] and len(r["_g"]) >= 2]),
        ("Partly correct (seen domain)",
         [r for r in recs if r["category"] not in UNSEEN and 0 < r["_tp"] < len(r["_g"] | r["_p"])]),
        ("Wrong — unseen domain (memorised training entities)",
         [r for r in recs if r["category"] in UNSEEN and r["_tp"] == 0 and r["parse_ok"]]),
        ("Malformed output (counted as empty)", [r for r in recs if not r["parse_ok"]]),
    ]
    rng = random.Random(args.seed)
    md = [f"# Test prediction examples — `{args.pred}`", ""]
    for title, sel in groups:
        md += [f"## {title} — {len(sel)} of {len(recs)} texts", "",
               "| id (domain) | text | gold | predicted |", "|---|---|---|---|"]
        sel = sorted(sel, key=lambda r: len(r["text"]))
        pick = rng.sample(sel[: max(30, args.per_group)], min(args.per_group, len(sel)))
        for r in pick:
            raw = r["raw_output"][:160].replace("|", "\\|")
            pred = fmt(r["pred"]) if r["parse_ok"] else (f"`{raw}`" if raw else "(empty output)")
            md.append(f"| {r['id']} ({r['category']}) | {r['text']} | {fmt(r['gold'])} | {pred} |")
        md.append("")
    open(args.out, "w", encoding="utf-8").write("\n".join(md))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
