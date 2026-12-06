# Running the study on a rented GPU

This is the exact sequence to run on RunPod / Vast.ai / Lambda / a university
server. Budget: **about one GPU-hour** for all nine runs on a single RTX 4090,
1.5–2.5 hours on a T4; the 30-epoch default with early stopping usually stops
well before the limit.

---

## 0. What you need on the machine

* Linux + CUDA 12.x (a T4, RTX 3090/4090, A4000 or better is plenty — the models are small)
* ~3 GB disk for the data and checkpoints
* a clone of this repository (the `data/` folder is included)

---

## 1. Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip

# Pick the wheel that matches the machine's CUDA. For CUDA 12.1:
pip install torch --index-url https://download.pytorch.org/whl/cu121
# (CUDA 11.8: .../whl/cu118 ; CPU-only: --index-url https://download.pytorch.org/whl/cpu)

pip install -r requirements.txt
```

If you hit `A module that was compiled using NumPy 1.x cannot be run in NumPy
2.x`, your PyTorch is 2.2 or older:

```bash
pip install "numpy<2"
```

Verify:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

`True` and the GPU name must appear before you continue.

---

## 2. Data

The verified splits are included in the repository:

```
data/en-de/{train,val,test}.{en,de}
data/en-fr/{train,val,test}.{en,fr}
data/en-cs/{train,val,test}.{en,cs}
```

Verify them against the recorded checksums (this is also what CI runs):

```bash
python - <<'PY'
import hashlib, json, os
card = json.load(open("data/dataset_card.json", encoding="utf-8"))
for pair, splits in card["pairs"].items():
    tgt = pair.split("-")[1]
    for split, meta in splits.items():
        for side, ext in (("src", "en"), ("tgt", tgt)):
            path = os.path.join("data", pair, f"{split}.{ext}")
            ok = hashlib.sha1(open(path, "rb").read()).hexdigest()[:16] == meta[f"sha1_{side}"]
            print(f"{pair:6s} {split:5s} {ext}: {'ok' if ok else 'MISMATCH'}")
PY
```

Every line must say `ok`. See [`data/README.md`](../data/README.md) for provenance.

---

## 3. Pre-flight check — do not skip this

```bash
python -m mtlab.selftest
```

Takes about a minute. Every line must print PASS. The important ones:

* `models: source padding is masked` — padding must not change predictions;
* `learning: <eos> is in the loss and is learnable` — this is the bug that
  silently broke the original notebooks;
* `decoding: beam search beats greedy on a constructed model`.

If anything fails, fix it before renting more GPU time.

---

## 4. Train

All nine experiments:

```bash
bash scripts/run_all.sh
```

or one at a time:

```bash
python -m mtlab.train --pair en-de --model transformer
python -m mtlab.train --pair en-de --model lstm_gru
python -m mtlab.train --pair en-de --model rnn_gru
python -m mtlab.train --pair en-fr --model transformer
...
```

Each run prints one line per epoch:

```
  epoch   7/30 | train 2.914 | val 2.634 | dev BLEU 34.12 | lr 5.83e-04 |  38.2s *
```

`*` marks a new best validation loss — that checkpoint is what gets evaluated on
the test set.

### If the connection drops

Every epoch writes `runs/<pair>/<model>_s13/last.pt`. Re-run with `--resume`:

```bash
python -m mtlab.train --pair en-fr --model lstm_gru --resume
```

`run_all.sh --resume` resumes whichever runs are incomplete and starts the rest.

### Useful overrides

| Flag | Meaning |
|---|---|
| `--epochs 40` | train longer (early stopping still applies) |
| `--batch-size 64` | if you hit an out-of-memory error (`eval_batch_size` is separate and safe) |
| `--eval-subset 300` | decode only 300 dev sentences per epoch → ~3× faster epochs |
| `--test-beam 4` | additionally evaluate the final model with beam search |
| `--limit-train 5000` | quick experiment on a subset (never use for the final numbers) |
| `--seed 1` | second seed (put it in a different run name with `--name`) |

Multiple seeds: `bash scripts/run_all.sh --name lstm_gru_s1 --seed 1` is not what
you want for all models; instead loop yourself, e.g.

```bash
for seed in 1 2; do
  for pair in en-de en-fr en-cs; do
    for model in transformer lstm_gru rnn_gru; do
      python -m mtlab.train --pair "$pair" --model "$model" --seed "$seed"
    done
  done
done
```

`mtlab.aggregate` detects several seeds and reports mean ± std automatically.

---

## 5. Results

```bash
python -m mtlab.aggregate --root runs --out results
```

Outputs:

```
results/summary.md          Markdown tables  (paste into REPORT.md)
results/tables.tex          LaTeX booktabs tables
results/test_scores.csv     every metric for every run
results/significance.csv    paired bootstrap p-values between models
results/figures/*.png       300 dpi figures for the thesis
results/report_data.json    raw data for the analysis notebook
```

Then open `notebooks/10_analysis.ipynb` for the qualitative comparison and the
error analysis.

---

## 6. Monitoring and cost

```bash
watch -n 20 nvidia-smi                     # GPU utilisation / memory
tail -f runs/en-de/transformer_s13/train.log
```

Rough timings on a T4 (fp16, batch 128, 29k pairs):

| Model | s / epoch | 30 epochs |
|---|---|---|
| Transformer | 20–35 | 10–18 min |
| LSTM–GRU | 25–40 | 12–20 min |
| RNN–GRU | 18–30 | 9–15 min |

So the full 3 × 3 grid is roughly **1.5–2.5 hours**, plus ~2 minutes of test
evaluation per run.

---

## 7. Common problems

| Symptom | Fix |
|---|---|
| `A module compiled using NumPy 1.x cannot be run in NumPy 2.x` | `pip install "numpy<2"` (or upgrade PyTorch) |
| `METEOR` / `ROUGE` show `n/a` in the results | the GPU box lacks `nltk` / `rouge-score`: `pip install nltk rouge-score`, then `python -m nltk.downloader wordnet omw-1.4 punkt punkt_tab averaged_perceptron_tagger averaged_perceptron_tagger_eng`, then `python -m mtlab.evaluate --all`. **No retraining needed.** |
| `ModuleNotFoundError: No module named 'spacy'` | `pip install spacy` (no language model download is needed) |
| `FileNotFoundError: data/en-de/train.en` | you are not in the repository root, or `data/` was not cloned (check `git lfs` / sparse checkout settings) |
| `RuntimeError: CUDA out of memory` | `--batch-size 64` |
| `Vocabulary mismatch between checkpoint and data` | you changed `--min-freq`/`--max-len` after training; re-train that run |
| `sequence length ... exceeds positional encoding capacity` | raised automatically from `--max-len`/`--max_decode-len`; only happens if you edit config directly |
| Ports / display errors from matplotlib on a headless server | already handled (`Agg` backend) |
| Metric is `0.00` | check `predictions.tsv`; a `0.00` BLEU with sensible hypotheses means the checkpoint is undertrained (check `best_epoch`) |

---

## 8. Downloading the results

Everything that matters is small:

```bash
tar czf results.tar.gz results runs/*/*/test_metrics.json runs/*/*/history.jsonl \
    runs/*/*/config.json runs/*/*/predictions.tsv
```

The `.pt` checkpoints are large; you only need them if you want to re-decode.
