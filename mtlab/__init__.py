# -*- coding: utf-8 -*-
"""mtlab -- a small, reproducible NMT research codebase.

Comparative analysis of Transformer, LSTM–GRU and RNN–GRU encoder–decoder
models for neural machine translation across three Multi30k language pairs
(English→German, English→French, English→Czech).

Modules
-------
config    experiment definition (pairs, hyper-parameters, paths)
data      tokenisation, vocabulary, batching
models    Transformer and recurrent encoder–decoder implementations
decoding  greedy and beam search
metrics   BLEU / chrF / chrF++ / TER / METEOR / ROUGE + bootstrap CIs
engine    training loop, checkpointing, experiment runner
train     CLI: train one (pair, model, seed)
evaluate  CLI: re-evaluate a finished run
aggregate CLI: tables, figures, significance tests
selftest  pre-flight checks (run this first!)
"""

__version__ = "1.0.0"
