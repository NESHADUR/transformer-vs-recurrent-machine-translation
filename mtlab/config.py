# -*- coding: utf-8 -*-
"""Central configuration for the multi-pair NMT comparison study.

Everything that defines an experiment lives here so that a run can be described
completely by ``(pair, model, seed)`` plus this file.  All hyper-parameters are
serialised into each run directory, which is what makes the reported numbers
reproducible.
"""
from __future__ import annotations

import os
from typing import Any, Dict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
RUNS_ROOT = os.path.join(PROJECT_ROOT, "runs")
CACHE_ROOT = os.path.join(PROJECT_ROOT, "data", "_cache")

# --------------------------------------------------------------------------- #
# Language pairs
# --------------------------------------------------------------------------- #
# ``spacy`` is the spaCy language code whose *tokenizer* we use.  We only need a
# tokenizer, so ``spacy.blank`` (the rule-based tokenizer shipped with spaCy) is
# enough and avoids downloading any statistical model; it produces exactly the
# same token boundaries as the corresponding ``*_core_news_sm`` pipeline.
PAIRS: Dict[str, Dict[str, Any]] = {
    "en-de": {
        "name": "English→German",
        "src_lang": "en", "tgt_lang": "de",
        "spacy_src": "en", "spacy_tgt": "de",
        "bleu_lang": "de",
        "dir": "en-de",
    },
    "en-fr": {
        "name": "English→French",
        "src_lang": "en", "tgt_lang": "fr",
        "spacy_src": "en", "spacy_tgt": "fr",
        "bleu_lang": "fr",
        "dir": "en-fr",
    },
    "en-cs": {
        "name": "English→Czech",
        "src_lang": "en", "tgt_lang": "cs",
        "spacy_src": "en", "spacy_tgt": "cs",
        "bleu_lang": "cs",
        "dir": "en-cs",
    },
}

PAIR_ORDER = ["en-de", "en-fr", "en-cs"]
MODEL_ORDER = ["transformer", "lstm_gru", "rnn_gru"]

MODEL_LABELS = {
    "transformer": "Transformer",
    "lstm_gru": "LSTM–GRU",
    "rnn_gru": "RNN–GRU",
}

# --------------------------------------------------------------------------- #
# Special tokens / data pipeline
# --------------------------------------------------------------------------- #
SPECIALS = ["<pad>", "<sos>", "<eos>", "<unk>"]
PAD, SOS, EOS, UNK = 0, 1, 2, 3

# --------------------------------------------------------------------------- #
# Model hyper-parameters
# --------------------------------------------------------------------------- #
# The three models are matched on: embedding size (256), hidden/representation
# size (256/512), number of layers (3 for the Transformer stack, 2 for the
# recurrent stacks), dropout (0.1), label smoothing (0.1) and batch size (128).
# Parameter counts are reported in the paper so that the comparison is honest
# about capacity differences.
MODEL_HPARAMS: Dict[str, Dict[str, Any]] = {
    "transformer": {
        "d_model": 256,
        "n_heads": 8,
        "n_layers": 3,
        "d_ff": 512,
        "dropout": 0.1,
        "warmup_steps": 4000,
        "scale_embedding": True,
    },
    "lstm_gru": {
        "emb_dim": 256,
        "hid_dim": 512,
        "n_layers": 2,
        "dropout": 0.1,
        "cell": "lstm",
    },
    "rnn_gru": {
        "emb_dim": 256,
        "hid_dim": 512,
        "n_layers": 2,
        "dropout": 0.1,
        "cell": "rnn",
    },
}

# --------------------------------------------------------------------------- #
# Training defaults
# --------------------------------------------------------------------------- #
TRAIN_DEFAULTS: Dict[str, Any] = {
    "seed": 13,
    "epochs": 50,
    "batch_size": 128,
    "eval_batch_size": 64,
    "max_len": 100,            # sentence pairs longer than this are filtered out
    "min_freq": 2,             # vocabulary minimum frequency
    "label_smoothing": 0.1,
    "grad_clip": 1.0,
    "patience": 6,             # early stopping on validation loss
    "lr": 1e-3,                # recurrent models (AdamW)
    "weight_decay": 1e-2,
    "max_decode_len": 100,     # hard cap for generated hypotheses
    "eval_subset": 0,          # 0 = decode the whole dev set every epoch
    "num_workers": 2,
    "amp": True,
    "tf_start": 1.0,           # teacher-forcing ratio at epoch 1
    "tf_end": 0.5,             # teacher-forcing ratio reached at the final epoch
}


def run_dir(runs_root: str, pair: str, model: str, seed: int) -> str:
    return os.path.join(runs_root, pair, f"{model}_s{seed}")


def build_config(pair: str, model: str, **overrides: Any) -> Dict[str, Any]:
    """Resolve the full configuration dictionary for one experiment."""
    if pair not in PAIRS:
        raise KeyError(f"unknown pair {pair!r}; choose from {list(PAIRS)}")
    if model not in MODEL_HPARAMS:
        raise KeyError(f"unknown model {model!r}; choose from {list(MODEL_HPARAMS)}")

    cfg: Dict[str, Any] = {
        "pair": pair,
        "model": model,
        "pair_name": PAIRS[pair]["name"],
        "data_dir": os.path.join(DATA_ROOT, PAIRS[pair]["dir"]),
        "src_lang": PAIRS[pair]["src_lang"],
        "tgt_lang": PAIRS[pair]["tgt_lang"],
        "spacy_src": PAIRS[pair]["spacy_src"],
        "spacy_tgt": PAIRS[pair]["spacy_tgt"],
        "bleu_lang": PAIRS[pair]["bleu_lang"],
        "special_tokens": list(SPECIALS),
        "model_hparams": dict(MODEL_HPARAMS[model]),
    }
    cfg.update(TRAIN_DEFAULTS)
    cfg.update(overrides)
    return cfg
