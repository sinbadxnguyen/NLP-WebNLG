"""Triple-level scoring used by part A to select checkpoints / decoding configs.

Definitions follow the assignment (member C's scorer is the official one; this
file must give the same numbers on the same inputs):
  * FULL TRIPLE match: subject, predicate and object strings all equal.
  * duplicates inside one prediction are counted once, order is ignored.
  * a malformed output counts as an empty prediction (strict, the group rule).
  * Micro P/R/F1 over all triples; Macro F1 = mean of per-text F1;
    Exact-set accuracy = predicted set == gold set; parse-error rate.
  * Breakdown by number of gold triples (1, 2, >=3) and by category (domain).
"""
from __future__ import annotations

from collections import defaultdict


def _prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def score(records: list[dict], strict: bool = True) -> dict:
    """records: dicts with keys gold (list of triples), pred (list of triples), parse_ok, category.

    strict=True (group rule, same as Task_B/webnlg.py score()): an output that is not
    well-formed counts as an EMPTY prediction. strict=False keeps the well-formed triples
    that could still be read from a malformed output (partial credit).
    """
    tp = n_pred = n_gold = 0
    macro, exact, bad = [], 0, 0
    groups = defaultdict(lambda: [0, 0, 0, 0])  # tp, pred, gold, n_texts
    for r in records:
        g = {tuple(t) for t in r["gold"]}
        p = {tuple(t) for t in r["pred"]} if (r.get("parse_ok", True) or not strict) else set()
        t = len(g & p)
        tp += t
        n_pred += len(p)
        n_gold += len(g)
        macro.append(1.0 if not g and not p else _prf(t, len(p), len(g))[2])
        exact += int(g == p)
        bad += int(not r.get("parse_ok", True))
        size = "1" if len(g) == 1 else "2" if len(g) == 2 else ">=3"
        for key in (f"size={size}", f"category={r.get('category', '')}"):
            acc = groups[key]
            acc[0] += t
            acc[1] += len(p)
            acc[2] += len(g)
            acc[3] += 1
    P, R, F = _prf(tp, n_pred, n_gold)
    n = max(len(records), 1)
    out = {"scoring": "strict" if strict else "lenient", "n_texts": len(records), "micro_p": P, "micro_r": R, "micro_f1": F,
           "macro_f1": sum(macro) / n, "exact_set_acc": exact / n, "parse_error_rate": bad / n,
           "n_pred_triples": n_pred, "n_gold_triples": n_gold, "breakdown": {}}
    for key in sorted(groups):
        t, pp, gg, nt = groups[key]
        p_, r_, f_ = _prf(t, pp, gg)
        out["breakdown"][key] = {"n_texts": nt, "p": p_, "r": r_, "f1": f_}
    return out


def short(m: dict) -> str:
    return (f"P={m['micro_p']:.4f} R={m['micro_r']:.4f} F1={m['micro_f1']:.4f} "
            f"macroF1={m['macro_f1']:.4f} exact={m['exact_set_acc']:.4f} parse_err={m['parse_error_rate']:.4f}")
