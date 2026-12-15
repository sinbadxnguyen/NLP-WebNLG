"""Autoregressive generation: greedy and beam search (tasks A3, A5).

Both decoders run the encoder once and then call the decoder step by step,
feeding back the tokens generated so far (no teacher forcing at inference).
"""
from __future__ import annotations

import torch


@torch.no_grad()
def greedy_decode(model, src, bos_id: int, eos_id: int, max_len: int) -> list[list[int]]:
    model.eval()
    B = src.size(0)
    memory, src_mask = model.encode(src)
    ys = torch.full((B, 1), bos_id, dtype=torch.long, device=src.device)
    done = torch.zeros(B, dtype=torch.bool, device=src.device)
    for _ in range(max_len):
        logits = model.decode(ys, memory, src_mask, src)[:, -1]  # (B, V) for the last position
        nxt = logits.argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
        ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
        done |= nxt == eos_id
        if done.all():
            break
    return [_strip(row[1:].tolist(), eos_id) for row in ys]


@torch.no_grad()
def beam_search(model, src, bos_id: int, eos_id: int, max_len: int, beam_size: int = 4,
                length_penalty: float = 0.6) -> list[list[int]]:
    """Batched beam search.

    Score of a finished hypothesis = log P(y|x) / lp(y),  lp(y) = ((5+|y|)/6)^alpha
    (Wu et al., 2016). alpha = 0 disables the length normalisation.
    """
    model.eval()
    B, k, dev = src.size(0), beam_size, src.device
    memory, src_mask = model.encode(src)
    memory = memory.repeat_interleave(k, dim=0)                    # (B*k, Ts, d)
    src_mask = src_mask.repeat_interleave(k, dim=0)
    src_rep = src.repeat_interleave(k, dim=0)
    ys = torch.full((B * k, 1), bos_id, dtype=torch.long, device=dev)
    beam_scores = torch.zeros(B, k, device=dev)
    beam_scores[:, 1:] = float("-inf")                             # only one live beam at t=0
    finished: list[list[tuple[float, list[int]]]] = [[] for _ in range(B)]
    batch_done = [False] * B

    def lp(n):
        return ((5.0 + n) / 6.0) ** length_penalty if length_penalty > 0 else 1.0

    for step in range(1, max_len + 1):
        logp = torch.log_softmax(model.decode(ys, memory, src_mask, src_rep)[:, -1].float(), dim=-1)  # (B*k, V)
        V = logp.size(-1)
        cand = (beam_scores.view(-1, 1) + logp).view(B, k * V)
        top_scores, top_idx = cand.topk(2 * k, dim=-1)              # 2k so k non-EOS always remain
        beam_idx, tok_idx = top_idx // V, top_idx % V

        new_rows, new_scores = [], []
        for b in range(B):
            rows, scores = [], []
            if not batch_done[b]:
                for sc, bi, ti in zip(top_scores[b].tolist(), beam_idx[b].tolist(), tok_idx[b].tolist()):
                    if sc == float("-inf"):
                        break
                    prev = ys[b * k + bi]
                    if ti == eos_id:
                        finished[b].append((sc / lp(step), prev[1:].tolist()))
                    else:
                        rows.append(torch.cat([prev, prev.new_tensor([ti])]))
                        scores.append(sc)
                    if len(rows) == k:
                        break
                # stop when the best live beam can no longer beat the worst kept finished one
                if len(finished[b]) >= k:
                    best_alive = max(scores) / lp(max_len) if scores and length_penalty > 0 else (max(scores) if scores else float("-inf"))
                    worst_fin = sorted(s for s, _ in finished[b])[-k]
                    if best_alive < worst_fin:
                        batch_done[b] = True
            while len(rows) < k:  # pad dead beams
                rows.append(torch.cat([ys[b * k], ys.new_tensor([eos_id])]))
                scores.append(float("-inf"))
            new_rows += rows
            new_scores.append(scores)
        ys = torch.stack(new_rows)
        beam_scores = torch.tensor(new_scores, device=dev)
        if all(batch_done):
            break

    out = []
    for b in range(B):
        if not finished[b]:  # nothing ended with EOS: take best live beam
            j = int(beam_scores[b].argmax())
            finished[b].append((0.0, ys[b * k + j, 1:].tolist()))
        best = max(finished[b], key=lambda x: x[0])[1]
        out.append(_strip(best, eos_id))
    return out


def _strip(ids: list[int], eos_id: int) -> list[int]:
    return ids[: ids.index(eos_id)] if eos_id in ids else ids
