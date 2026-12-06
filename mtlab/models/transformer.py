# -*- coding: utf-8 -*-
"""Transformer encoder–decoder, faithful to Vaswani et al. (2017).

Differences from the notebook version that matter for correctness:

* source padding is masked in **both** encoder self-attention and
  encoder–decoder attention (the notebook passed one broadcast mask that also
  leaked into the decoder's cross-attention);
* the target mask is built from the *shifted* target and is passed only to the
  decoder's self-attention;
* embeddings are scaled by ``sqrt(d_model)`` and dropout is applied to every
  sub-layer output before the residual connection, as in the paper;
* ``forward`` returns logits aligned one-to-one with ``tgt[:, 1:]``, so the loss
  includes the end-of-sentence token.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """mask: bool tensor broadcastable to (B, H, T_q, T_k); True = keep."""
        B = q.size(0)

        def split(x):
            return x.view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)

        q, k, v = split(self.wq(q)), split(self.wk(k)), split(self.wv(v))
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if mask is not None:
            mask = mask.to(torch.bool)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = self.dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, -1, self.d_model)
        return self.wo(out)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        self.max_len = max_len

    def forward(self, x):
        if x.size(1) > self.max_len:
            raise ValueError(f"sequence length {x.size(1)} exceeds positional encoding "
                             f"capacity {self.max_len}; raise --max-len")
        return self.dropout(x + self.pe[:, : x.size(1), :].to(x.dtype))


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.drop1(self.self_attn(x, x, x, src_mask)))
        x = self.norm2(x + self.drop2(self.ffn(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.norm1(x + self.drop1(self.self_attn(x, x, x, tgt_mask)))
        x = self.norm2(x + self.drop2(self.cross_attn(x, memory, memory, src_mask)))
        x = self.norm3(x + self.drop3(self.ffn(x)))
        return x


class TransformerState:
    """Incremental decoding state for beam search.

    The decoder is re-run over the whole prefix at every step.  This trades a
    little speed (O(T^2) instead of O(T)) for a much simpler and less
    error-prone implementation than a hand-written KV cache.
    """

    __slots__ = ("model", "memory", "src_mask", "prefix")

    def __init__(self, model, memory, src_mask, prefix):
        self.model = model
        self.memory = memory
        self.src_mask = src_mask
        self.prefix = prefix

    def expand(self, k: int) -> "TransformerState":
        return TransformerState(
            self.model,
            self.memory.repeat_interleave(k, dim=0),
            self.src_mask.repeat_interleave(k, dim=0),
            self.prefix.repeat_interleave(k, dim=0),
        )

    def reorder(self, index: torch.Tensor) -> "TransformerState":
        return TransformerState(
            self.model,
            self.memory.index_select(0, index),
            self.src_mask.index_select(0, index),
            self.prefix.index_select(0, index),
        )

    def step(self, tokens: torch.Tensor) -> torch.Tensor:
        self.prefix = torch.cat([self.prefix, tokens.unsqueeze(1)], dim=1)
        tgt_mask = self.model.make_tgt_mask(self.prefix)
        logits = self.model.decode(self.prefix, self.memory, self.src_mask, tgt_mask)
        return logits[:, -1, :]


class Transformer(nn.Module):
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, d_model: int = 256,
                 n_heads: int = 8, n_layers: int = 3, d_ff: int = 512,
                 dropout: float = 0.1, max_len: int = 256, pad_idx: int = 0,
                 scale_embedding: bool = True):
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model
        self.tgt_vocab_size = tgt_vocab_size
        self.scale_embedding = scale_embedding

        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.decoder_layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

        self._init_parameters()

    def _init_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # xavier_uniform_ above also touches the embedding matrices: restore the
        # zero row that padding_idx requires.
        with torch.no_grad():
            self.src_embedding.weight[self.pad_idx].zero_()
            self.tgt_embedding.weight[self.pad_idx].zero_()

    # -- masks ------------------------------------------------------------ #
    def make_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        # (B, 1, 1, S), True where the source token is not padding.
        return (src != self.pad_idx)[:, None, None, :]

    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        # (B, 1, T, T): causal AND non-padding keys.
        T = tgt.size(1)
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=tgt.device))
        pad = (tgt != self.pad_idx)[:, None, None, :]
        return pad & causal

    # -- modules ---------------------------------------------------------- #
    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        x = self.src_embedding(src)
        if self.scale_embedding:
            x = x * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return x

    def decode(self, tgt: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor,
               tgt_mask: torch.Tensor) -> torch.Tensor:
        x = self.tgt_embedding(tgt)
        if self.scale_embedding:
            x = x * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        for layer in self.decoder_layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.fc_out(x)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor, tf_ratio: float = 0.0) -> torch.Tensor:
        src_mask = self.make_src_mask(src)
        memory = self.encode(src, src_mask)
        tgt_mask = self.make_tgt_mask(tgt_in)
        return self.decode(tgt_in, memory, src_mask, tgt_mask)

    # -- decoding --------------------------------------------------------- #
    def decode_init(self, src: torch.Tensor) -> TransformerState:
        src_mask = self.make_src_mask(src)
        memory = self.encode(src, src_mask)
        prefix = torch.empty((src.size(0), 0), dtype=torch.long, device=src.device)
        return TransformerState(self, memory, src_mask, prefix)


def build_transformer(src_vocab_size: int, tgt_vocab_size: int, cfg: dict,
                      pad_idx: int = 0, max_len: int = 256) -> Transformer:
    return Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        d_ff=int(cfg["d_ff"]),
        dropout=float(cfg["dropout"]),
        max_len=max_len,
        pad_idx=pad_idx,
        scale_embedding=bool(cfg.get("scale_embedding", True)),
    )
