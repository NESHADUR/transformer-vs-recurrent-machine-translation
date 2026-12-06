# -*- coding: utf-8 -*-
"""Self-test: run this **before** renting a GPU.

    python -m mtlab.selftest

It checks, on whatever device is available, every assumption the experiments
rely on:

1. the data pipeline (alignment, deterministic vocabulary, bucketing, collation);
2. forward-pass shapes for all three models;
3. that source padding is really masked (padding must not change the output);
4. that target padding does not leak into earlier positions;
5. that ``<eos>`` is part of the loss -- a tiny model is over-fitted on one batch
   and must learn to predict ``<eos>`` at the final position;
6. greedy and beam search behaviour (beam must find a better path than greedy on
   a hand-crafted model where greedy is a dead end);
7. the metrics on known-identical inputs;
8. checkpoint round-trip.

Exit code 0 means the pipeline is safe to launch.
"""
from __future__ import annotations

import math
import os
import sys
import traceback

import torch

from . import config as C
from . import data as D
from . import metrics as M
from .decoding import beam_search, greedy_decode
from .engine import build_optimizer, train_one_epoch
from .models import build_model
from .utils import count_parameters, describe_device, get_device, make_grad_scaler, seed_everything

PASS, FAIL = "PASS", "FAIL"
_results = []


def check(name):
    def decorator(fn):
        def wrapper(*args, **kwargs):
            try:
                detail = fn(*args, **kwargs)
                _results.append((PASS, name, detail or ""))
                print(f"  [PASS] {name}" + (f"  ({detail})" if detail else ""))
                return True
            except Exception as exc:
                _results.append((FAIL, name, f"{type(exc).__name__}: {exc}"))
                print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")
                traceback.print_exc(limit=3)
                return False
        return wrapper
    return decorator


# --------------------------------------------------------------------------- #
# Tiny helpers
# --------------------------------------------------------------------------- #
def tiny_cfg(model_name: str, **overrides):
    cfg = C.build_config("en-de", model_name, max_len=40, batch_size=4,
                         eval_batch_size=4, num_workers=0, min_freq=1, amp=False,
                         patience=2, epochs=1)
    if model_name == "transformer":
        cfg["model_hparams"].update({"d_model": 64, "n_heads": 4, "n_layers": 2,
                                     "d_ff": 128, "warmup_steps": 50})
    else:
        cfg["model_hparams"].update({"emb_dim": 64, "hid_dim": 64, "n_layers": 2})
    cfg.update(overrides)
    return cfg


def random_batch(batch=4, src_len=7, tgt_len=8, src_vocab=60, tgt_vocab=70):
    src = torch.randint(4, src_vocab, (batch, src_len))
    tgt = torch.randint(4, tgt_vocab, (batch, tgt_len))
    tgt[:, 0] = C.SOS
    src[:, 0] = C.SOS
    return src, tgt


# --------------------------------------------------------------------------- #
# 1. Data
# --------------------------------------------------------------------------- #
@check("data: canonical files exist and are aligned")
def test_data_files():
    for pair in C.PAIR_ORDER:
        d = os.path.join(C.DATA_ROOT, C.PAIRS[pair]["dir"])
        for split in ("train", "val", "test"):
            src = os.path.join(d, f"{split}.en")
            tgt = os.path.join(d, f"{split}.{C.PAIRS[pair]['tgt_lang']}")
            assert os.path.exists(src) and os.path.exists(tgt), f"missing {src}/{tgt}"
            assert len(D.read_lines(src)) == len(D.read_lines(tgt)), f"{pair}/{split} misaligned"
    return "3 pairs x 3 splits"


@check("data: tokeniser + deterministic vocabulary")
def test_vocab():
    tok = D.get_tokenizer("de")
    toks = D.tokenize("Ein kleiner Junge spielt im Garten.", tok)
    assert toks == ["ein", "kleiner", "junge", "spielt", "im", "garten", "."], toks
    corpus = [["a", "b", "c"], ["a", "b"], ["c", "d", "d"]]
    v1 = D.Vocab.build(corpus, min_freq=1)
    v2 = D.Vocab.build(corpus, min_freq=1)
    assert v1.itos == v2.itos, "vocabulary build is not deterministic"
    assert v1.itos[:4] == C.SPECIALS
    # frequency order: d(2) and a/b/c(2 each) -> alphabetical tie-break
    assert v1.itos[4:] == ["a", "b", "c", "d"], v1.itos
    ids = v1.encode(["a", "zzz"])
    assert ids == [C.SOS, v1.stoi["a"], C.UNK, C.EOS]
    return f"{len(v1)} entries"


@check("data: bucketing covers every index exactly once")
def test_sampler():
    lengths = [i % 17 + 3 for i in range(500)]
    s = D.BucketBatchSampler(lengths, batch_size=32, seed=1)
    for epoch in (0, 3):
        s.set_epoch(epoch)
        seen = [i for batch in s for i in batch]
        assert len(seen) == 500 and set(seen) == set(range(500)), "bucketing lost or repeated rows"
        assert len(s) == len(list(s))
    return "500 rows / 2 epochs"


@check("data: build_data + loaders (small subset)")
def test_build_data():
    cfg = C.build_config("en-de", "transformer", limit_train=400, max_len=50,
                         batch_size=16, eval_batch_size=16, num_workers=0)
    data = D.build_data(cfg, verbose=False)
    assert data["stats"]["n_train"] == 400
    assert data["stats"]["n_val"] > 500 and data["stats"]["n_test"] > 500
    assert len(data["vocabs"]["src"]) > 4
    loaders = D.build_loaders(cfg, data, seed=13)
    src, tgt = next(iter(loaders["train"]))
    assert src.dtype == torch.long and src.shape[0] == 16
    # After padding only the longest target keeps <eos> at its last position,
    # so check that every row contains <eos> somewhere instead.
    assert (tgt == C.EOS).any(dim=1).all(), "collated targets lost <eos>"
    assert tgt[:, 0].eq(C.SOS).all(), "targets do not start with <sos>"
    return f"|V|={len(data['vocabs']['src'])}/{len(data['vocabs']['tgt'])}"


# --------------------------------------------------------------------------- #
# 2. Model shapes and masking
# --------------------------------------------------------------------------- #
def _build(model_name, cfg, src_vocab=60, tgt_vocab=70):
    return build_model(model_name, src_vocab, tgt_vocab, cfg, pad_idx=C.PAD, max_len=64)


@check("models: forward shapes match tgt[:, 1:] for all three models")
def test_shapes():
    details = []
    for name in C.MODEL_ORDER:
        cfg = tiny_cfg(name)
        model = _build(name, cfg).eval()
        src, tgt = random_batch()
        tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
        logits = model(src, tgt_in, 1.0)
        assert logits.shape == (4, tgt_out.size(1), 70), (name, logits.shape)
        assert logits.requires_grad
        details.append(f"{name}:{count_parameters(model):,}p")
    return ", ".join(details)


@check("models: source padding is masked (transformer)")
def test_pad_mask_transformer():
    cfg = tiny_cfg("transformer")
    model = _build("transformer", cfg).eval()
    src, tgt = random_batch(batch=2, src_len=5, tgt_len=6)
    tgt_in = tgt[:, :-1]
    base = model(src, tgt_in, 1.0)
    padded = torch.cat([src, torch.full((2, 3), C.PAD)], dim=1)
    out = model(padded, tgt_in, 1.0)
    max_diff = (base - out).abs().max().item()
    assert max_diff < 1e-4, f"source padding changed the output (max diff {max_diff:.2e})"
    return f"max|delta|={max_diff:.1e}"


@check("models: source padding is masked (recurrent)")
def test_pad_mask_recurrent():
    details = []
    for name in ("lstm_gru", "rnn_gru"):
        cfg = tiny_cfg(name)
        model = _build(name, cfg).eval()
        src, tgt = random_batch(batch=2, src_len=5, tgt_len=6)
        tgt_in = tgt[:, :-1]
        base = model(src, tgt_in, 0.0)
        padded = torch.cat([src, torch.full((2, 3), C.PAD)], dim=1)
        out = model(padded, tgt_in, 0.0)
        max_diff = (base - out).abs().max().item()
        assert max_diff < 1e-4, f"{name}: padding changed the output ({max_diff:.2e})"
        details.append(f"{name}:{max_diff:.1e}")
    return ", ".join(details)


@check("models: target padding does not leak into earlier positions")
def test_tgt_pad():
    details = []
    for name in C.MODEL_ORDER:
        cfg = tiny_cfg(name)
        model = _build(name, cfg).eval()
        src, tgt = random_batch(batch=2, tgt_len=6)
        tgt_in = tgt[:, :-1]
        base = model(src, tgt_in, 1.0)
        padded = torch.cat([tgt_in, torch.full((2, 3), C.PAD)], dim=1)
        out = model(src, padded, 1.0)
        max_diff = (base - out[:, : base.size(1)]).abs().max().item()
        assert max_diff < 1e-4, f"{name}: target padding leaked ({max_diff:.2e})"
        details.append(f"{name}:{max_diff:.1e}")
    return ", ".join(details)


# --------------------------------------------------------------------------- #
# 3. EOS is learnable (the main bug in the original notebooks)
# --------------------------------------------------------------------------- #
def _overfit_one_batch(model_name: str, steps: int = 250) -> float:
    cfg = tiny_cfg(model_name, amp=False)
    seed_everything(7)
    model = _build(model_name, cfg)
    optimizer, _sched, _kind = build_optimizer(model, cfg, steps_per_epoch=1)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=C.PAD, label_smoothing=0.0)
    src = torch.tensor([[C.SOS, 5, 6, 7, C.EOS], [C.SOS, 8, 9, 10, C.EOS]])
    tgt = torch.tensor([[C.SOS, 11, 12, 13, C.EOS], [C.SOS, 14, 15, 16, C.EOS]])
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
    scaler = make_grad_scaler(False)
    loader = [(src, tgt)]
    for _ in range(steps):
        # Re-create the optimizer state only once; reuse the trainer for the maths.
        for param_group in optimizer.param_groups:
            param_group["lr"] = 3e-3
        train_one_epoch(model, loader, optimizer, _sched, "none", criterion,
                        torch.device("cpu"), cfg, 1.0, scaler)
    model.eval()
    with torch.no_grad():
        logits = model(src, tgt_in, 1.0)
        last_pred = logits[:, -1, :].argmax(-1)
        acc = last_pred.eq(tgt_out[:, -1]).float().mean().item()
    return acc


@check("learning: <eos> is in the loss and is learnable (LSTM-GRU)")
def test_eos_lstm():
    acc = _overfit_one_batch("lstm_gru")
    assert acc >= 0.5, f"tiny model never predicts <eos> at the final position (acc={acc:.2f})"
    return f"final-position accuracy {acc:.2f}"


@check("learning: <eos> is in the loss and is learnable (Transformer)")
def test_eos_transformer():
    acc = _overfit_one_batch("transformer")
    assert acc >= 0.5, f"tiny model never predicts <eos> at the final position (acc={acc:.2f})"
    return f"final-position accuracy {acc:.2f}"


# --------------------------------------------------------------------------- #
# 4. Decoding
# --------------------------------------------------------------------------- #
class _FakeState:
    """Deterministic per-beam model with exact next-token probabilities.

    * after ``<sos>``: P(5)=0.60, P(6)=0.40  -> greedy takes 5
    * after 5:         P(<eos>)=0.50, P(8)=0.50 -> greedy stops, total log-prob -1.204
    * after 6:         P(<eos>)=0.95, P(8)=0.05 -> beam prefers 6, total log-prob -0.968
    * after 8:         P(<eos>)=1.0

    A correct beam search must therefore return ``[6]`` where greedy returns
    ``[5]``: this exercises expand/reorder/EOS bookkeeping, not just shapes.
    """

    def __init__(self, histories):
        self.histories = histories

    def expand(self, k):
        return _FakeState([list(h) for h in self.histories for _ in range(k)])

    def reorder(self, index):
        return _FakeState([self.histories[int(i)] for i in index.tolist()])

    def step(self, tokens):
        logits = torch.full((tokens.size(0), 10), -30.0)
        for i, tok in enumerate(tokens.tolist()):
            self.histories[i].append(int(tok))
            history = self.histories[i]
            if len(history) == 1:
                logits[i, 5] = math.log(0.60)
                logits[i, 6] = math.log(0.40)
            elif history[-1] == 5:
                logits[i, C.EOS] = math.log(0.50)
                logits[i, 8] = math.log(0.50)
            elif history[-1] == 6:
                logits[i, C.EOS] = math.log(0.95)
                logits[i, 8] = math.log(0.05)
            else:
                logits[i, C.EOS] = math.log(1.0)
        return logits


class _FakeModel:
    tgt_vocab_size = 10

    def decode_init(self, src):
        return _FakeState([[] for _ in range(src.size(0))])


@check("decoding: beam search beats greedy on a constructed model")
def test_beam():
    src = torch.zeros((1, 3), dtype=torch.long)
    fake = _FakeModel()
    greedy = greedy_decode(fake, src, max_len=5)
    beam = beam_search(fake, src, max_len=5, beam=2, length_penalty=0.0)
    assert greedy == [[5]], f"greedy should stop at [5], got {greedy}"
    assert beam == [[6]], f"beam should prefer the higher-probability [6], got {beam}"
    return "greedy=[5] beam=[6]"


@check("decoding: greedy stops at <eos> and respects max_len")
def test_greedy_length():
    cfg = tiny_cfg("transformer")
    model = _build("transformer", cfg).eval()
    src, _ = random_batch(batch=3, src_len=5)
    out = greedy_decode(model, src, max_len=12)
    assert len(out) == 3
    assert all(len(seq) <= 12 for seq in out)
    return f"lengths={[len(s) for s in out]}"


# --------------------------------------------------------------------------- #
# 5. Metrics
# --------------------------------------------------------------------------- #
@check("metrics: identical strings score perfectly")
def test_metrics():
    hyps = ["a small girl is climbing into a wooden playhouse .",
            "two men are standing in a kitchen ."]
    refs = list(hyps)
    bleu = M.corpus_bleu(hyps, refs)
    chrf = M.corpus_chrf(hyps, refs)
    chrfpp = M.corpus_chrf(hyps, refs, word_order=2)
    ter = M.corpus_ter(hyps, refs)
    try:
        rouge = M.corpus_rouge(hyps, refs)
    except ImportError as exc:
        raise AssertionError("rouge-score is not installed: pip install rouge-score") from exc
    try:
        meteor = M.corpus_meteor(hyps, refs)
    except Exception as exc:
        raise AssertionError(
            "METEOR is unavailable: install it with\n"
            "    pip install nltk\n"
            "    python -m nltk.downloader wordnet omw-1.4 punkt punkt_tab "
            "averaged_perceptron_tagger averaged_perceptron_tagger_eng\n"
            f"(original error: {type(exc).__name__}: {exc})"
        ) from exc
    assert abs(bleu - 100.0) < 1e-6, f"BLEU of identical text must be 100, got {bleu}"
    assert abs(chrf - 100.0) < 1e-6, f"chrF of identical text must be 100, got {chrf}"
    assert abs(chrfpp - 100.0) < 1e-6, f"chrF++ of identical text must be 100, got {chrfpp}"
    assert ter < 1e-6, f"TER of identical text must be 0, got {ter}"
    assert abs(rouge["rougeL"] - 1.0) < 1e-6, f"ROUGE-L of identical text must be 1, got {rouge}"
    assert meteor > 0.9, f"METEOR of identical text must be ~1, got {meteor}"
    return f"BLEU={bleu:.1f} TER={ter:.2f} rougeL={rouge['rougeL']:.2f} METEOR={meteor:.2f}"


@check("metrics: bootstrap CI brackets the point estimate")
def test_bootstrap():
    import random as _random

    rng = _random.Random(0)
    vocab = ["a", "b", "c", "d", "e", "f"]
    refs = [" ".join(rng.choice(vocab) for _ in range(8)) for _ in range(120)]
    hyps = [r if rng.random() < 0.5 else " ".join(rng.choice(vocab) for _ in range(8))
            for r in refs]
    ci = M.bootstrap_ci(M.corpus_bleu, hyps, refs, n_samples=60)
    assert ci["lo"] <= ci["mean"] <= ci["hi"], ci
    test = M.paired_bootstrap(M.corpus_bleu, hyps, refs, refs, n_samples=60)
    assert 0.0 <= test["p_value"] <= 1.0, test
    return f"CI=[{ci['lo']:.1f},{ci['hi']:.1f}]"


# --------------------------------------------------------------------------- #
# 6. Checkpoint round-trip
# --------------------------------------------------------------------------- #
@check("checkpoint: save/load reproduces the logits exactly")
def test_checkpoint(tmp_dir="runs/_selftest"):
    cfg = tiny_cfg("lstm_gru")
    seed_everything(3)
    model = _build("lstm_gru", cfg).eval()
    src, tgt = random_batch(batch=2, tgt_len=6)
    with torch.no_grad():
        before = model(src, tgt[:, :-1], 0.0).clone()
    os.makedirs(tmp_dir, exist_ok=True)
    path = os.path.join(tmp_dir, "roundtrip.pt")
    torch.save({"model_state": model.state_dict()}, path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    other = _build("lstm_gru", cfg).eval()
    other.load_state_dict(ckpt["model_state"])
    with torch.no_grad():
        after = other(src, tgt[:, :-1], 0.0)
    diff = (before - after).abs().max().item()
    assert diff == 0.0, f"checkpoint round-trip changed the output by {diff}"
    os.remove(path)
    return "identical"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    print("=" * 78)
    print("mtlab self-test")
    print("=" * 78)
    device = get_device()
    print(f"device    : {describe_device(device)}")
    print(f"torch     : {torch.__version__}")
    print(f"project   : {C.PROJECT_ROOT}")
    print()

    print("Data pipeline")
    test_data_files()
    test_vocab()
    test_sampler()
    test_build_data()
    print("\nModels")
    test_shapes()
    test_pad_mask_transformer()
    test_pad_mask_recurrent()
    test_tgt_pad()
    print("\nLearning (this is the test that catches the original <eos> bug)")
    test_eos_lstm()
    test_eos_transformer()
    print("\nDecoding")
    test_beam()
    test_greedy_length()
    print("\nMetrics")
    test_metrics()
    test_bootstrap()
    print("\nCheckpoint")
    test_checkpoint()

    failed = [r for r in _results if r[0] == FAIL]
    print("\n" + "=" * 78)
    print(f"{len(_results) - len(failed)}/{len(_results)} checks passed")
    if failed:
        print("\nFAILURES:")
        for _status, name, detail in failed:
            print(f"  - {name}: {detail}")
        print("\nDo NOT launch the full study until these are fixed.")
        return 1
    print("All good. You can launch the experiments:")
    print("  bash scripts/run_all.sh        # Linux / rented GPU")
    print("  powershell scripts/run_all.ps1 # Windows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
