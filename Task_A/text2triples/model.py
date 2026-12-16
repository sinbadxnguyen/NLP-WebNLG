"""Transformer encoder-decoder written from scratch (tasks A2, A3).

Follows "Attention Is All You Need" (Vaswani et al., 2017). Every block is
implemented by hand - only nn.Linear / nn.Parameter / nn.Dropout and plain
tensor ops are used. PyTorch's built-in Transformer, TransformerEncoder/Decoder,
MultiheadAttention, fused scaled-dot-product attention and LayerNorm modules
are NOT used (tests/sanity_check.py verifies this).

Baseline = Transformer-base: N=6 encoder + 6 decoder layers, d_model=512,
h=8 heads, d_ff=2048, dropout=0.1, post-LN, shared (tied) embeddings.

Improvement switches (task A5, see README):
  * norm_first=True  -> Pre-LN residual blocks (Xiong et al., 2020), more stable
                        when training a deep model from scratch on a small dataset.
  * copy=True        -> pointer-generator copy head (See et al., 2017): the final
                        distribution mixes generating from the vocabulary and copying
                        a source token, so entity names never seen in training can
                        still be produced by pointing at the input text.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    vocab_size: int
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 2048
    n_enc_layers: int = 6
    n_dec_layers: int = 6
    dropout: float = 0.1
    max_len: int = 512
    pad_id: int = 0
    tie_embeddings: bool = True
    norm_first: bool = False  # False = original post-LN
    copy: bool = False        # pointer-generator copy head (improvement)

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class TokenEmbedding(nn.Module):
    """Input / output embedding: lookup table scaled by sqrt(d_model) (paper Sec. 3.4)."""

    def __init__(self, vocab_size: int, d_model: int, pad_id: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, d_model))
        nn.init.normal_(self.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.weight[pad_id].zero_()
        self.scale = math.sqrt(d_model)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.weight[ids] * self.scale  # (B, T, d)


class SinusoidalPositionalEncoding(nn.Module):
    """PE(pos, 2i) = sin(pos / 10000^(2i/d)),  PE(pos, 2i+1) = cos(pos / 10000^(2i/d))."""

    def __init__(self, d_model: int, max_len: int, dropout: float):
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)          # (L, 1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        if T > self.pe.size(0):
            raise ValueError(f"sequence length {T} > max_len {self.pe.size(0)}")
        return self.dropout(x + self.pe[:T].unsqueeze(0).to(x.dtype))


class LayerNorm(nn.Module):
    """LayerNorm(x) = gamma * (x - mean) / sqrt(var + eps) + beta, over the last dim."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()  # compute statistics in fp32 (safe under AMP)
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        y = (x - mean) / torch.sqrt(var + self.eps)
        return (self.gamma * y + self.beta).to(dtype)


def scaled_dot_product_attention(q, k, v, mask=None, dropout: nn.Dropout | None = None):
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V.

    q: (B, h, Tq, d_k), k/v: (B, h, Tk, d_k)
    mask: bool tensor broadcastable to (B, h, Tq, Tk); True = may attend, False = blocked.
    """
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)       # (B, h, Tq, Tk)
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    if dropout is not None:
        attn = dropout(attn)
    return torch.matmul(attn, v), attn


class MultiHeadAttention(nn.Module):
    """MultiHead(Q,K,V) = Concat(head_1..head_h) W^O,  head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V).

    Used three ways: encoder self-attention (padding mask), decoder masked
    self-attention (padding + causal mask) and encoder-decoder cross-attention
    (queries from the decoder, keys/values from the encoder memory).
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.last_attn = None  # kept for visualisation

    def _split(self, x):  # (B, T, d) -> (B, h, T, d_k)
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None, store_attn: bool = False):
        q = self._split(self.w_q(query))
        k = self._split(self.w_k(key))
        v = self._split(self.w_v(value))
        out, attn = scaled_dot_product_attention(q, k, v, mask, self.attn_dropout)
        if store_attn:
            self.last_attn = attn.detach()
        B, _, T, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, T, self.h * self.d_k)  # concat heads
        return self.w_o(out)


class PositionwiseFeedForward(nn.Module):
    """FFN(x) = max(0, x W1 + b1) W2 + b2."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.dropout(F.relu(self.w1(x))))


class ResidualSublayer(nn.Module):
    """Residual connection + LayerNorm around any sub-layer.

    post-LN (paper):  x = LayerNorm(x + Dropout(Sublayer(x)))
    pre-LN (A5):      x = x + Dropout(Sublayer(LayerNorm(x)))
    """

    def __init__(self, d_model: int, dropout: float, norm_first: bool):
        super().__init__()
        self.norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm_first = norm_first

    def forward(self, x, sublayer):
        if self.norm_first:
            return x + self.dropout(sublayer(self.norm(x)))
        return self.norm(x + self.dropout(sublayer(x)))


# --------------------------------------------------------------------------- #
# Encoder / decoder
# --------------------------------------------------------------------------- #
class EncoderLayer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ffn = PositionwiseFeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.sub1 = ResidualSublayer(cfg.d_model, cfg.dropout, cfg.norm_first)
        self.sub2 = ResidualSublayer(cfg.d_model, cfg.dropout, cfg.norm_first)

    def forward(self, x, src_mask):
        x = self.sub1(x, lambda y: self.self_attn(y, y, y, src_mask))
        return self.sub2(x, self.ffn)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ffn = PositionwiseFeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.sub1 = ResidualSublayer(cfg.d_model, cfg.dropout, cfg.norm_first)
        self.sub2 = ResidualSublayer(cfg.d_model, cfg.dropout, cfg.norm_first)
        self.sub3 = ResidualSublayer(cfg.d_model, cfg.dropout, cfg.norm_first)

    def forward(self, x, memory, tgt_mask, mem_mask, store_attn=False):
        x = self.sub1(x, lambda y: self.self_attn(y, y, y, tgt_mask))                  # masked self-attn
        x = self.sub2(x, lambda y: self.cross_attn(y, memory, memory, mem_mask, store_attn))  # cross-attn
        return self.sub3(x, self.ffn)


class Encoder(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.n_enc_layers)])
        self.final_norm = LayerNorm(cfg.d_model) if cfg.norm_first else nn.Identity()

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.final_norm(x)


class Decoder(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.n_dec_layers)])
        self.final_norm = LayerNorm(cfg.d_model) if cfg.norm_first else nn.Identity()

    def forward(self, x, memory, tgt_mask, mem_mask, store_attn=False):
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, mem_mask, store_attn)
        return self.final_norm(x)


# --------------------------------------------------------------------------- #
# Masks
# --------------------------------------------------------------------------- #
def make_padding_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """(B, T) -> (B, 1, 1, T) bool; True where the key position is a real token."""
    return (ids != pad_id).unsqueeze(1).unsqueeze(2)


def make_causal_mask(T: int, device) -> torch.Tensor:
    """(1, 1, T, T) lower-triangular bool; position i may attend to j <= i only."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(0)


class CopyHead(nn.Module):
    """Pointer-generator output layer.

    a_t      = softmax(h_t W_q (M W_k)^T / sqrt(d))            copy attention over source positions
    c_t      = a_t M                                          copy context
    p_gen    = sigmoid(w^T [h_t ; c_t] + b)                   probability of generating
    P(w)     = p_gen * softmax(logits)_w + (1 - p_gen) * sum_{j: x_j = w} a_t,j

    Returns log P(w). Because log_softmax(log P) == log P, the usual cross-entropy,
    greedy argmax and beam log-softmax code work unchanged on this output.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(2 * d_model, 1)
        self.scale = d_model ** -0.5
        self.last_p_gen = None

    def forward(self, h, memory, src_ids, src_mask, logits):
        with torch.autocast(device_type=h.device.type, enabled=False):  # mixture of probs needs fp32
            return self._forward(h.float(), memory.float(), src_ids, src_mask, logits.float())

    def _forward(self, h, memory, src_ids, src_mask, logits):
        scores = torch.matmul(self.w_q(h), self.w_k(memory).transpose(1, 2)) * self.scale  # (B, T, S)
        scores = scores.masked_fill(~src_mask.squeeze(1), float("-inf"))                  # mask is (B,1,1,S)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, memory)                                                  # (B, T, d)
        p_gen = torch.sigmoid(self.gate(torch.cat([h, ctx], dim=-1)))                     # (B, T, 1)
        probs = p_gen * torch.softmax(logits, dim=-1)
        idx = src_ids.unsqueeze(1).expand(-1, h.size(1), -1)                              # (B, T, S)
        probs = probs.scatter_add(-1, idx, (1.0 - p_gen) * attn)
        self.last_p_gen = p_gen.detach()
        return torch.log(probs.clamp_min(1e-12))


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
class Transformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.src_embed = TokenEmbedding(cfg.vocab_size, cfg.d_model, cfg.pad_id)
        self.tgt_embed = self.src_embed if cfg.tie_embeddings else TokenEmbedding(cfg.vocab_size, cfg.d_model, cfg.pad_id)
        self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, cfg.max_len, cfg.dropout)
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)
        # output projection (pre-softmax linear). With tie_embeddings it reuses the embedding matrix.
        self.out_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        if not cfg.tie_embeddings:
            self.out_proj = nn.Parameter(torch.empty(cfg.vocab_size, cfg.d_model))
            nn.init.xavier_uniform_(self.out_proj)
        self.copy_head = CopyHead(cfg.d_model) if cfg.copy else None
        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1 and "embed" not in name and "out_proj" not in name:
                nn.init.xavier_uniform_(p)

    # -- pieces used by training and by incremental decoding ----------------- #
    def encode(self, src):
        src_mask = make_padding_mask(src, self.cfg.pad_id)
        memory = self.encoder(self.pos_enc(self.src_embed(src)), src_mask)
        return memory, src_mask

    def decode(self, dec_in, memory, src_mask, src=None, store_attn=False):
        """Returns logits (B, T, V); with the copy head, log-probabilities (same use)."""
        T = dec_in.size(1)
        tgt_mask = make_padding_mask(dec_in, self.cfg.pad_id) & make_causal_mask(T, dec_in.device)
        h = self.decoder(self.pos_enc(self.tgt_embed(dec_in)), memory, tgt_mask, src_mask, store_attn)
        logits = self.project(h)
        if self.copy_head is None:
            return logits
        if src is None:
            raise ValueError("copy model needs the source ids in decode()")
        return self.copy_head(h, memory, src, src_mask, logits)

    def project(self, h):
        W = self.src_embed.weight if self.cfg.tie_embeddings else self.out_proj
        return F.linear(h, W, self.out_bias)  # (B, T, V) logits

    def forward(self, src, dec_in):
        """Teacher forcing: dec_in = <bos> y1..y_{n}, returns logits for y1..y_n <eos>."""
        memory, src_mask = self.encode(src)
        return self.decode(dec_in, memory, src_mask, src)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
