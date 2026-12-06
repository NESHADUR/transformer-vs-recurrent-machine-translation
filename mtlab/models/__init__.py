# -*- coding: utf-8 -*-
"""Model factory."""
from __future__ import annotations

from typing import Dict

import torch.nn as nn

from .recurrent import RecurrentNMT, build_recurrent
from .transformer import Transformer, build_transformer

__all__ = ["build_model", "Transformer", "RecurrentNMT"]


def build_model(model_name: str, src_vocab_size: int, tgt_vocab_size: int,
                cfg: Dict, pad_idx: int = 0, max_len: int = 256) -> nn.Module:
    hparams = cfg["model_hparams"]
    if model_name == "transformer":
        return build_transformer(src_vocab_size, tgt_vocab_size, hparams,
                                 pad_idx=pad_idx, max_len=max_len)
    if model_name in ("lstm_gru", "rnn_gru"):
        return build_recurrent(src_vocab_size, tgt_vocab_size, hparams, pad_idx=pad_idx)
    raise ValueError(f"unknown model {model_name!r}")
