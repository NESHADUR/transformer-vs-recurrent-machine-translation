# Comparative Analysis of RNN–GRU, LSTM–GRU and Transformer Models for Neural Machine Translation across Three Language Pairs

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
![Runs](https://img.shields.io/badge/experiments-9%20trained%20models-success)

This repository presents a comparative study of three sequence-to-sequence
architectures for neural machine translation (NMT): an `RNN–GRU` model, an
`LSTM–GRU` model, and a Transformer. Each architecture is trained and evaluated
on three English-to-X pairs from Multi30k (`English→German`, `English→French` and
`English→Czech`), giving nine trained models in total.

The two recurrent models use a GRU decoder with masked Bahdanau attention and
differ only in the encoder cell (vanilla `RNN vs. LSTM`), which isolates the
effect of the recurrent unit. The Transformer follows the standard
encoder–decoder design with multi-head self-attention. All models are trained
on the same 29,000 sentence pairs with identical preprocessing, vocabulary
construction and early-stopping criterion. They are evaluated on freely
generated (greedy-decoded) translations rather than teacher-forced predictions.

![Test BLEU by language pair](results/figures/fig_bleu_by_pair.png)

## Key findings

* **The Transformer is the best model on all three pairs, and significantly**
  (+6.40 / +5.70 / +2.55 BLEU over LSTM–GRU; all six paired bootstrap tests
  p < 0.001) — while using **less than half** the parameters of the recurrent
  models (9.5 M vs 21.3 M on En→De). The advantage is architectural, not a
  capacity effect.
* **The LSTM and RNN encoders are statistically indistinguishable**
  (Δ BLEU −0.86 / −0.74 / +0.33; p = 0.136 / 0.104 / 0.496). The LSTM's ~15 %
  extra parameters buy no measurable quality at this data scale.
* **The Transformer emits far fewer `<unk>` tokens** than the recurrent models on
  the same vocabulary (4.0 % vs 6.4–7.0 % on En→De), suggesting that global
  attention copies rare source words more effectively than a fixed-size
  recurrent state.
* **Czech is much harder for every architecture** (19.4 vs 33–35 BLEU), the
  expected consequence of a word-level vocabulary for a morphologically rich
  target language.

## Results

Test-set BLEU (sacrebleu, corpus-level), best-validation-loss checkpoint, greedy
decoding, 95 % percentile bootstrap confidence intervals:

| Pair  | Transformer              | LSTM–GRU             | RNN–GRU              |
| ----- | ------------------------ | -------------------- | -------------------- |
| En→De | **34.58** [32.85, 36.16] | 28.18 [26.56, 29.77] | 29.04 [27.29, 30.35] |
| En→Fr | **33.47** [32.06, 34.89] | 27.78 [26.44, 28.92] | 28.52 [27.18, 29.80] |
| En→Cs | **19.40** [18.03, 20.72] | 16.85 [15.54, 18.04] | 16.52 [15.27, 17.68] |

Full results — chrF, chrF++, TER, METEOR, ROUGE-L, parameters and cost — are in
[`results/summary.md`](results/summary.md) (with CSV and LaTeX equivalents), the
paired significance tests in [`results/significance.csv`](results/significance.csv),
and the figures in [`results/figures/`](results/figures).

![All metrics](results/figures/fig_metrics_grid.png)

## Method

### Models

| Model       | Encoder                                  | Decoder     | Attention              | En→De params | En→Fr   | En→Cs   |
| ----------- | ---------------------------------------- | ----------- | ---------------------- | ------------ | ------- | ------- |
| Transformer | 3 layers, d_model 256, 8 heads, d_ff 512 | 3 layers    | multi-head dot-product | 9.49 M       | 8.78 M  | 10.78 M |
| LSTM–GRU    | 2-layer LSTM, emb 256, hidden 512        | 2-layer GRU | Bahdanau (masked)      | 21.33 M      | 19.20 M | 25.20 M |
| RNN–GRU     | 2-layer RNN, emb 256, hidden 512         | 2-layer GRU | Bahdanau (masked)      | 18.57 M      | 16.44 M | 22.44 M |

### Data

[Multi30k](https://github.com/multi30k/dataset) (Elliott et al., 2016, 2017).
The splits are verified and sentence-aligned; the training and validation
English sentences are identical across the three pairs, so cross-pair numbers
reflect the target language rather than a different source set.

| Pair  | Train  | Validation | Test                  |
| ----- | ------ | ---------- | --------------------- |
| En→De | 29,000 | 1,014      | 1,000 (Multi30k 2016) |
| En→Fr | 29,000 | 1,014      | 1,071 (Multi30k 2017) |
| En→Cs | 29,000 | 1,014      | 1,071 (Multi30k 2017) |

Tokenisation: spaCy rule-based tokenizer, lower-cased, word-level vocabulary
built on the training split with `min_freq = 2`. Pairs longer than 100 tokens are
dropped. See [`data/README.md`](data/README.md) for provenance and checksums.

### Training protocol

Identical for all nine runs: batch size 128 with length bucketing, up to 30
epochs, early stopping (patience 6) on validation loss, label smoothing 0.1,
dropout 0.1, gradient clipping 1.0, fp16 mixed precision. The Transformer uses
Adam(0.9, 0.98) with the Noam warm-up schedule; the recurrent models use AdamW at
1e-3 with `ReduceLROnPlateau` — the standard choice for each family. Model
selection uses validation loss only; the test set is decoded once, from the
selected checkpoint.

### Evaluation

All metrics are computed on **freely generated** hypotheses (greedy decoding),
never on teacher-forced predictions:

| Metric        | Implementation                                                    |
| ------------- | ----------------------------------------------------------------- |
| BLEU          | sacrebleu, corpus level, whitespace tokenisation                  |
| chrF / chrF++ | sacrebleu character n-gram F-score (6-gram; ++ adds word bigrams) |
| TER           | sacrebleu translation edit rate (lower is better)                 |
| METEOR        | NLTK (approximate for non-English; chrF++ is the primary metric)  |
| ROUGE-1/2/L   | rouge-score, no stemming (Porter is English-specific)             |

Uncertainty is quantified with 95 % percentile bootstrap confidence intervals
over test sentences (500 resamples) and paired bootstrap significance tests
between models on the same test set.

## Repository structure

```
.
├── mtlab/                  # library: data pipeline, models, training, evaluation
│   ├── config.py           # pairs, hyper-parameters, paths
│   ├── data.py             # tokenisation (cached), vocabulary, bucketed batching
│   ├── models/
│   │   ├── transformer.py
│   │   └── recurrent.py    # LSTM–GRU and RNN–GRU (shared decoder + attention)
│   ├── decoding.py         # greedy and beam search
│   ├── metrics.py          # BLEU / chrF / chrF++ / TER / METEOR / ROUGE + bootstrap
│   ├── engine.py           # training loop, checkpointing, experiment runner
│   ├── train.py            # CLI: train one (pair, model, seed)
│   ├── evaluate.py         # CLI: re-evaluate a finished run
│   ├── aggregate.py        # CLI: tables, figures, significance tests
│   └── selftest.py         # pre-flight checks
├── notebooks/              # 01–09: one notebook per experiment, 10: cross-model analysis
├── scripts/                # run_all.sh / run_all.ps1
├── data/                   # verified Multi30k splits (see data/README.md)
├── results/                # tables, figures, significance tests, exported predictions
└── docs/                   # GPU setup and troubleshooting
```

## Getting started

```bash
git clone https://github.com/NESHADUR/transformer-vs-recurrent-machine-translation.git
cd transformer-vs-recurrent-machine-translation

python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r requirements.txt

python -m mtlab.selftest        # ~1 min; every check must pass
```

`selftest` verifies the data pipeline, the three model forward passes, masking
invariance, the loss (including `<eos>`), greedy and beam search, the metrics and
checkpoint round-tripping. It is fast enough to run before every experiment.

## Reproducing the experiments

All nine runs (about an hour on a single RTX 4090; ~2 h on a T4):

```bash
bash scripts/run_all.sh          # Linux / rented GPU
# or
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```

One run at a time:

```bash
python -m mtlab.train --pair en-de --model transformer --seed 13
python -m mtlab.train --pair en-cs --model lstm_gru   --seed 13
```

Then build the tables and figures:

```bash
python -m mtlab.aggregate --root runs --out results
```

Run directories (`runs/<pair>/<model>_s<seed>/`) contain `config.json` (fully
resolved configuration), `environment.json`, `history.jsonl` (one record per
epoch), `best.pt`, `last.pt`, `test_metrics.json` and `predictions.tsv`.
Training can be resumed after an interruption with `--resume`.

## Notebooks

| Notebook                     | Experiment                                                 |
| ---------------------------- | ---------------------------------------------------------- |
| `01_en-de_transformer.ipynb` | English→German · Transformer                               |
| `02_en-de_lstm_gru.ipynb`    | English→German · LSTM–GRU                                  |
| `03_en-de_rnn_gru.ipynb`     | English→German · RNN–GRU                                   |
| `04_en-fr_transformer.ipynb` | English→French · Transformer                               |
| `05_en-fr_lstm_gru.ipynb`    | English→French · LSTM–GRU                                  |
| `06_en-fr_rnn_gru.ipynb`     | English→French · RNN–GRU                                   |
| `07_en-cs_transformer.ipynb` | English→Czech · Transformer                                |
| `08_en-cs_lstm_gru.ipynb`    | English→Czech · LSTM–GRU                                   |
| `09_en-cs_rnn_gru.ipynb`     | English→Czech · RNN–GRU                                    |
| `10_analysis.ipynb`          | Cross-model comparison, significance, qualitative analysis |

Each experiment notebook can reuse an existing run without retraining by setting
`TRAIN = False` in its configuration cell.

## Reproducibility notes

* Every RNG (Python, NumPy, PyTorch, CUDA) is seeded, and the seed is re-applied
  at the start of every epoch, so a resumed run continues deterministically.
* Vocabulary construction is deterministic (frequency, then alphabetical order).
* Each run stores its fully resolved configuration, environment (torch/CUDA/GPU
  versions) and git commit next to the weights.
* Exact bitwise reproduction across different GPUs is not guaranteed because of
  cuDNN kernel selection; scores typically vary by < 0.2 BLEU.
* The reported numbers come from a single seed (13). The pipeline accepts
  `--seed`, and `mtlab.aggregate` reports mean ± standard deviation
  automatically when several seeds are present.

## Limitations

* **Word-level vocabulary.** Czech would benefit substantially from subword
  tokenisation (BPE/SentencePiece); this is the most promising follow-up and the
  main reason all Czech scores are low.
* **One seed per configuration**, so the confidence intervals quantify test-set
  sampling noise rather than run-to-run variance.
* **Different official test sets** for En–De (2016) and En–Fr/En–Cs (2017), so
  cross-pair comparisons are descriptive.
* **One translation direction** (English → X) only.
* **Transformer inference speed is a lower bound**: the decoder is implemented
  without a KV cache, so it recomputes the prefix at every step. The parameter
  counts are the implementation-independent efficiency comparison.

## Citation

```bibtex
@misc{neshadur2026nmt,
  title        = {Comparative Analysis of RNN--GRU, LSTM--GRU and Transformer
                  Models for Neural Machine Translation across Three Language Pairs},
  author       = {NESHADUR},
  year         = {2026},
  howpublished = {\url{https://github.com/NESHADUR/transformer-vs-recurrent-machine-translation}},
  note         = {Source code and trained-model results}
}
```

## Acknowledgements

Built with [PyTorch](https://pytorch.org), [spaCy](https://spacy.io),
[sacrebleu](https://github.com/mjpost/sacrebleu),
[NLTK](https://www.nltk.org) and
[rouge-score](https://github.com/google-research/google-research/tree/master/rouge).
Dataset: Multi30k (Elliott et al., 2016, 2017).

## License

Code released under the MIT License — see [LICENSE](LICENSE).
The Multi30k text in `data/` is redistributed for reproducibility only; see
[`data/README.md`](data/README.md) for its provenance and terms.
