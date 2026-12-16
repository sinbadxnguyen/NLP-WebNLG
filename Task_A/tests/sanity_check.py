"""Unit / sanity checks for part A. Runs on CPU in about a minute, no dataset download.

    python tests/sanity_check.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402

from text2triples.data import Example, TripleDataset, linearize, make_collate, parse_triples  # noqa: E402
from text2triples.decoding import beam_search, greedy_decode  # noqa: E402
from text2triples.metrics import score  # noqa: E402
from text2triples.model import (Transformer, TransformerConfig, make_causal_mask,  # noqa: E402
                                make_padding_mask, scaled_dot_product_attention)
from text2triples.tokenizer import Text2TripleTokenizer  # noqa: E402

torch.manual_seed(0)
PASSED = []


def check(name, cond):
    assert cond, name
    PASSED.append(name)
    print(f"  ok  {name}")


EXAMPLES = [
    Example("e1", "Aarhus Airport serves the city of Aarhus, Denmark.",
            [("Aarhus_Airport", "cityServed", '"Aarhus, Denmark"')]),
    Example("e2", "The runway length of Aarhus Airport is 2776.0 and it is 25 metres above sea level.",
            [("Aarhus_Airport", "runwayLength", "2776.0"), ("Aarhus_Airport", "elevationAboveTheSeaLevel_(in_metres)", "25.0")]),
    Example("e3", "Alan Bean was born in Wheeler, Texas and was a crew member of Apollo 12 operated by NASA.",
            [("Alan_Bean", "birthPlace", "Wheeler,_Texas"), ("Alan_Bean", "was a crew member of", "Apollo_12"),
             ("Apollo_12", "operator", "NASA")]),
    Example("e4", "Abilene, Texas is in the United States.", [("Abilene,_Texas", "country", "United_States")]),
]


def main():
    print("[1] linearise / parse")
    for e in EXAMPLES:
        trip, ok = parse_triples(linearize(e.triples))
        check(f"round trip {e.id}", ok and trip == e.triples)
    _, ok = parse_triples("Aarhus <P> x <O> y")
    check("text before first <S> -> parse error", not ok)
    t, ok = parse_triples("<S> a <P> b <O> c <S> a <P> b <O> c <S> d <P>")
    check("duplicate removed + broken tail flagged", t == [("a", "b", "c")] and not ok)
    check("empty output -> parse error", parse_triples("")[1] is False)

    print("[2] metrics (group check: 2 gold, 1 correct prediction -> P=1, R=0.5)")
    m = score([{"gold": EXAMPLES[1].triples, "pred": [EXAMPLES[1].triples[0]], "parse_ok": True, "category": "Airport"}])
    check("P=1.0", abs(m["micro_p"] - 1) < 1e-9)
    check("R=0.5", abs(m["micro_r"] - 0.5) < 1e-9)
    m = score([{"gold": EXAMPLES[1].triples, "pred": list(reversed(EXAMPLES[1].triples)) * 2, "parse_ok": True}])
    check("order + duplicates ignored -> F1=1, exact=1", m["micro_f1"] == 1 and m["exact_set_acc"] == 1)
    m = score([{"gold": EXAMPLES[0].triples, "pred": [("Aarhus_Airport", "city", '"Aarhus, Denmark"')], "parse_ok": True}])
    check("wrong relation -> F1=0", m["micro_f1"] == 0)

    print("[3] tokenizer (trained on toy train set only)")
    texts = [x for e in EXAMPLES for x in (e.text, linearize(e.triples))] * 20
    tok = Text2TripleTokenizer.train(texts, vocab_size=400, min_frequency=1)
    check("PAD=0", tok.pad_id == 0)
    for e in EXAMPLES:
        lin = linearize(e.triples)
        check(f"decode(encode) {e.id}", parse_triples(tok.decode(tok.encode(lin)))[0] == e.triples)

    print("[4] collate: teacher forcing shift")
    ds = TripleDataset(EXAMPLES, tok, 64, 96)
    batch = make_collate(tok.pad_id, tok.bos_id, tok.eos_id)([ds[i] for i in range(len(ds))])
    check("dec_in starts with BOS", bool((batch["dec_in"][:, 0] == tok.bos_id).all()))
    n = len(ds.tgt[0])
    check("labels = dec_in shifted left", batch["labels"][0, : n].tolist() == batch["dec_in"][0, 1: n + 1].tolist())
    check("labels end with EOS then PAD", batch["labels"][0, n].item() == tok.eos_id
          and bool((batch["labels"][0, n + 1:] == tok.pad_id).all()))

    print("[5] attention + masks")
    q = torch.randn(2, 4, 5, 8)
    mask = make_causal_mask(5, "cpu")
    out, attn = scaled_dot_product_attention(q, q, q, mask)
    check("softmax rows sum to 1", torch.allclose(attn.sum(-1), torch.ones(2, 4, 5)))
    check("causal: no weight on future keys", float(attn.triu(1).abs().sum()) == 0.0)
    ids = torch.tensor([[5, 6, 7, 0, 0]])
    check("padding mask shape/values", make_padding_mask(ids, 0).squeeze().tolist() == [True, True, True, False, False])

    cfg = TransformerConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_ff=128, n_enc_layers=2,
                            n_dec_layers=2, dropout=0.0, max_len=128)
    model = Transformer(cfg).eval()
    src = batch["src"][:1]
    dec = batch["dec_in"][:1, :10]
    with torch.no_grad():
        full = model(src, dec)
        changed = dec.clone()
        changed[0, 6:] = 9
        part = model(src, changed)
    check("causal: changing future tokens keeps earlier logits", torch.allclose(full[0, :6], part[0, :6], atol=1e-5))
    with torch.no_grad():
        padded = torch.cat([src, torch.zeros(1, 7, dtype=torch.long)], 1)
        check("padding mask: extra PAD in source changes nothing",
              torch.allclose(model(src, dec), model(padded, dec), atol=1e-5))

    print("[6] Transformer-base size")
    base = Transformer(TransformerConfig(vocab_size=16000))
    nb = base.num_parameters()
    print(f"      Transformer-base, vocab 16k, tied: {nb:,} params")
    check("6+6 layers, 8 heads", len(base.encoder.layers) == 6 and len(base.decoder.layers) == 6
          and base.encoder.layers[0].self_attn.h == 8)
    del base

    print("[7] overfit 4 examples (training + autoregressive decoding end to end)")
    for norm_first in (False, True):
        torch.manual_seed(0)
        cfg = TransformerConfig(vocab_size=tok.vocab_size, d_model=64, n_heads=4, d_ff=128, n_enc_layers=2,
                                n_dec_layers=2, dropout=0.0, max_len=128, norm_first=norm_first)
        model = Transformer(cfg)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        for _ in range(300):
            model.train()
            logits = model(batch["src"], batch["dec_in"])
            loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), batch["labels"].view(-1),
                                                     ignore_index=tok.pad_id)
            opt.zero_grad()
            loss.backward()
            opt.step()
        greedy = greedy_decode(model, batch["src"], tok.bos_id, tok.eos_id, 96)
        beam = beam_search(model, batch["src"], tok.bos_id, tok.eos_id, 96, beam_size=3)
        tag = "pre-LN" if norm_first else "post-LN"
        check(f"{tag}: loss < 0.05 (got {loss.item():.4f})", loss.item() < 0.05)
        for name, hyps in (("greedy", greedy), ("beam", beam)):
            got = [parse_triples(tok.decode(h))[0] for h in hyps]
            check(f"{tag}: {name} decoding reproduces all 4 triple sets", got == [e.triples for e in EXAMPLES])

    print("[7b] <U> format + copy head")
    for e in EXAMPLES:
        check(f"<U> round trip {e.id}", parse_triples(linearize(e.triples, True))[0] == e.triples)
    texts_u = [x for e in EXAMPLES for x in (e.text, linearize(e.triples, True))] * 20
    tok_u = Text2TripleTokenizer.train(texts_u + ["<U>"], vocab_size=400, min_frequency=1)
    for e in EXAMPLES:
        check(f"<U> decode(encode) {e.id}",
              parse_triples(tok_u.decode(tok_u.encode(linearize(e.triples, True))))[0] == e.triples)
    ds_u = TripleDataset(EXAMPLES, tok_u, 64, 96, split_underscore=True)
    bu = make_collate(tok_u.pad_id, tok_u.bos_id, tok_u.eos_id)([ds_u[i] for i in range(len(ds_u))])
    torch.manual_seed(0)
    cfg = TransformerConfig(vocab_size=tok_u.vocab_size, d_model=64, n_heads=4, d_ff=128, n_enc_layers=2,
                            n_dec_layers=2, dropout=0.0, max_len=128, copy=True)
    model = Transformer(cfg)
    with torch.no_grad():
        lp = model(bu["src"], bu["dec_in"])
    check("copy head: probabilities sum to 1", torch.allclose(lp.exp().sum(-1), torch.ones(lp.shape[:2]), atol=1e-4))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(300):
        model.train()
        out = model(bu["src"], bu["dec_in"])
        loss = torch.nn.functional.cross_entropy(out.view(-1, out.size(-1)), bu["labels"].view(-1),
                                                 ignore_index=tok_u.pad_id)
        opt.zero_grad()
        loss.backward()
        opt.step()
    check(f"copy: loss < 0.05 (got {loss.item():.4f})", loss.item() < 0.05)
    for name, hyps in (("greedy", greedy_decode(model, bu["src"], tok_u.bos_id, tok_u.eos_id, 96)),
                       ("beam", beam_search(model, bu["src"], tok_u.bos_id, tok_u.eos_id, 96, beam_size=3))):
        got = [parse_triples(tok_u.decode(h))[0] for h in hyps]
        check(f"copy: {name} decoding reproduces all 4 triple sets", got == [e.triples for e in EXAMPLES])

    print("[8] no forbidden modules")
    src_dir = os.path.join(os.path.dirname(__file__), "..", "text2triples")
    code = "".join(open(os.path.join(src_dir, f), encoding="utf-8").read()
                   for f in os.listdir(src_dir) if f.endswith(".py"))
    for bad in ("nn.Transformer(", "nn.TransformerEncoder", "nn.TransformerDecoder", "nn.MultiheadAttention",
                "F.scaled_dot_product_attention", "nn.LayerNorm("):
        check(f"not used: {bad}", bad not in code)

    print(f"\nALL {len(PASSED)} CHECKS PASSED")


if __name__ == "__main__":
    main()
