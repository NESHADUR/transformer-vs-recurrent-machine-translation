# -*- coding: utf-8 -*-
"""Recurrent encoder–GRU decoder with Bahdanau attention.

The two recurrent baselines of the study share this file verbatim and differ
**only** in the encoder cell (``nn.RNN`` vs ``nn.LSTM``).  Everything else --
embedding size, hidden size, depth, dropout, the attention module, the GRU
decoder, the output layer, the optimiser and the schedule -- is identical, so a
difference in scores can be attributed to the encoder cell and nothing else.

Fixes relative to the notebook version:

* the source padding mask is applied inside the attention (the notebooks let
  the decoder attend to ``<pad>`` positions);
* the decoder loop covers the whole target, so ``<eos>`` is part of the loss
  (the notebooks' off-by-one loop removed the last target token, which is
  exactly ``<eos>`` -- the models could never learn to stop);
* the training-time teacher-forcing ratio is a parameter instead of a hard-coded
  0.5, and evaluation is fully deterministic (ratio 0 for greedy decoding,
  1.0 for the validation loss).
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BahdanauAttention(nn.Module):
    """Additive attention with key masking."""

    def __init__(self, hid_dim: int):
        super().__init__()
        self.W = nn.Linear(hid_dim * 2, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, query: torch.Tensor, keys: torch.Tensor,
                key_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # query: (B, H)   keys: (B, S, H)   key_mask: (B, S) bool
        src_len = keys.size(1)
        q = query.unsqueeze(1).expand(-1, src_len, -1)
        energy = torch.tanh(self.W(torch.cat([q, keys], dim=-1)))
        scores = self.v(energy).squeeze(-1)                      # (B, S)
        scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)
        alpha = F.softmax(scores, dim=-1)                        # (B, S)
        context = torch.bmm(alpha.unsqueeze(1), keys).squeeze(1)  # (B, H)
        return context, alpha


class RecurrentEncoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hid_dim: int, n_layers: int,
                 dropout: float, cell: str, pad_idx: int = 0):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        rnn_dropout = dropout if n_layers > 1 else 0.0
        if cell == "lstm":
            self.rnn = nn.LSTM(emb_dim, hid_dim, num_layers=n_layers, batch_first=True,
                               dropout=rnn_dropout)
        elif cell == "rnn":
            self.rnn = nn.RNN(emb_dim, hid_dim, num_layers=n_layers, batch_first=True,
                              dropout=rnn_dropout, nonlinearity="tanh")
        elif cell == "gru":
            self.rnn = nn.GRU(emb_dim, hid_dim, num_layers=n_layers, batch_first=True,
                              dropout=rnn_dropout)
        else:
            raise ValueError(f"unknown cell {cell!r}")
        self.cell = cell

    def forward(self, src: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a padded batch.

        ``pack_padded_sequence`` is essential here: without it the final hidden
        state would be the state *after consuming the padding tokens*, so a
        sentence's encoding (and therefore every translation) would depend on
        which sentences happened to share its batch.  Packing makes the encoder
        invariant to padding.
        """
        x = self.dropout(self.embedding(src))
        lengths = (src != self.pad_idx).sum(dim=1).clamp(min=1).to("cpu")
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True,
                                                   enforce_sorted=False)
        packed_out, hidden = self.rnn(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True,
                                                      total_length=src.size(1))
        if isinstance(hidden, tuple):          # LSTM -> (h, c); the GRU decoder needs h
            hidden = hidden[0]
        return outputs, hidden.contiguous()


class GRUDecoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hid_dim: int, n_layers: int,
                 dropout: float, pad_idx: int = 0):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.attention = BahdanauAttention(hid_dim)
        gru_dropout = dropout if n_layers > 1 else 0.0
        self.gru = nn.GRU(emb_dim + hid_dim, hid_dim, num_layers=n_layers,
                          batch_first=True, dropout=gru_dropout)
        self.fc_out = nn.Linear(emb_dim + hid_dim * 2, vocab_size)

    def step(self, token: torch.Tensor, hidden: torch.Tensor, memory: torch.Tensor,
             memory_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # token: (B,)  hidden: (L, B, H)  memory: (B, S, H)  memory_mask: (B, S)
        embedded = self.dropout(self.embedding(token.unsqueeze(1)))     # (B, 1, E)
        context, _ = self.attention(hidden[-1], memory, memory_mask)    # (B, H)
        gru_input = torch.cat([embedded, context.unsqueeze(1)], dim=-1)  # (B, 1, E+H)
        output, hidden = self.gru(gru_input, hidden)                    # (B, 1, H)
        output = output.squeeze(1)
        logits = self.fc_out(torch.cat([output, context, embedded.squeeze(1)], dim=-1))
        return logits, hidden


class RecurrentState:
    __slots__ = ("decoder", "memory", "memory_mask", "hidden")

    def __init__(self, decoder, memory, memory_mask, hidden):
        self.decoder = decoder
        self.memory = memory
        self.memory_mask = memory_mask
        self.hidden = hidden

    def expand(self, k: int) -> "RecurrentState":
        return RecurrentState(
            self.decoder,
            self.memory.repeat_interleave(k, dim=0),
            self.memory_mask.repeat_interleave(k, dim=0),
            self.hidden.repeat_interleave(k, dim=1),
        )

    def reorder(self, index: torch.Tensor) -> "RecurrentState":
        return RecurrentState(
            self.decoder,
            self.memory.index_select(0, index),
            self.memory_mask.index_select(0, index),
            self.hidden.index_select(1, index),
        )

    def step(self, tokens: torch.Tensor) -> torch.Tensor:
        logits, self.hidden = self.decoder.step(tokens, self.hidden, self.memory, self.memory_mask)
        return logits


class RecurrentNMT(nn.Module):
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, emb_dim: int = 256,
                 hid_dim: int = 512, n_layers: int = 2, dropout: float = 0.1,
                 cell: str = "lstm", pad_idx: int = 0):
        super().__init__()
        self.pad_idx = pad_idx
        self.tgt_vocab_size = tgt_vocab_size
        self.cell = cell
        self.encoder = RecurrentEncoder(src_vocab_size, emb_dim, hid_dim, n_layers,
                                        dropout, cell, pad_idx=pad_idx)
        self.decoder = GRUDecoder(tgt_vocab_size, emb_dim, hid_dim, n_layers,
                                  dropout, pad_idx=pad_idx)

    def encode(self, src: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        memory, hidden = self.encoder(src)
        memory_mask = src != self.pad_idx
        return memory, memory_mask, hidden

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor,
                tf_ratio: float = 0.0) -> torch.Tensor:
        """Return logits of shape (B, T-1, V); position t predicts ``tgt[:, t+1]``.

        ``tgt_in`` must be ``tgt[:, :-1]``.  Because the loop runs over every
        position of ``tgt_in``, the final position predicts the last real target
        token *and* ``<eos>`` is never dropped.
        """
        memory, memory_mask, hidden = self.encode(src)
        steps = tgt_in.size(1)
        outputs = []
        inp = tgt_in[:, 0]
        for t in range(steps):
            logits, hidden = self.decoder.step(inp, hidden, memory, memory_mask)
            outputs.append(logits)
            if t + 1 < steps:
                teacher = tgt_in[:, t + 1]
                if tf_ratio >= 1.0:
                    inp = teacher
                elif tf_ratio <= 0.0:
                    inp = logits.argmax(dim=-1)
                else:
                    pred = logits.argmax(dim=-1)
                    use_teacher = torch.rand(1).item() < tf_ratio
                    inp = teacher if use_teacher else pred
        return torch.stack(outputs, dim=1)

    def decode_init(self, src: torch.Tensor) -> RecurrentState:
        memory, memory_mask, hidden = self.encode(src)
        return RecurrentState(self.decoder, memory, memory_mask, hidden)


def build_recurrent(src_vocab_size: int, tgt_vocab_size: int, cfg: dict,
                    pad_idx: int = 0) -> RecurrentNMT:
    return RecurrentNMT(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        emb_dim=int(cfg["emb_dim"]),
        hid_dim=int(cfg["hid_dim"]),
        n_layers=int(cfg["n_layers"]),
        dropout=float(cfg["dropout"]),
        cell=str(cfg.get("cell", "lstm")),
        pad_idx=pad_idx,
    )
