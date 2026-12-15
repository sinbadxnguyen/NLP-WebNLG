"""Shared helper: run a model over a TripleDataset and build scored records."""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from .data import make_collate, parse_triples
from .decoding import beam_search, greedy_decode


@torch.no_grad()
def generate_records(model, dataset, tok, device, max_gen_len: int, beam_size: int = 1,
                     length_penalty: float = 0.6, batch_size: int = 64, amp_dtype=None) -> list[dict]:
    collate = make_collate(tok.pad_id, tok.bos_id, tok.eos_id)
    # sort by length for speed, restore order afterwards
    order = sorted(range(len(dataset)), key=lambda i: len(dataset.src[i]))
    loader = DataLoader([dataset[i] for i in order], batch_size=batch_size, shuffle=False, collate_fn=collate)
    out: dict[int, dict] = {}
    model.eval()
    for batch in loader:
        src = batch["src"].to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            if beam_size <= 1:
                hyps = greedy_decode(model, src, tok.bos_id, tok.eos_id, max_gen_len)
            else:
                hyps = beam_search(model, src, tok.bos_id, tok.eos_id, max_gen_len, beam_size, length_penalty)
        for idx, ids in zip(batch["idx"].tolist(), hyps):
            ex = dataset.examples[idx]
            raw = tok.decode(ids)
            pred, ok = parse_triples(raw)
            out[idx] = {"id": ex.id, "text": ex.text, "category": ex.category,
                        "gold": [list(t) for t in ex.triples], "raw_output": raw,
                        "pred": [list(t) for t in pred], "parse_ok": ok}
    return [out[i] for i in range(len(dataset))]
