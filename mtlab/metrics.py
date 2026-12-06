# -*- coding: utf-8 -*-
"""Automatic evaluation metrics.

The original notebooks reported BLEU/METEOR/ROUGE computed on *teacher-forced*
next-token predictions, averaged per batch.  That is not a translation metric:
the model sees the reference prefix while predicting every token, which is why a
20-epoch LSTM appeared to reach BLEU 52.  Here every metric is computed on
freely generated hypotheses, corpus-level, with bootstrap confidence intervals.

Metrics
-------
BLEU      sacrebleu, whitespace tokenisation (the text is already tokenised)
chrF      sacrebleu character n-gram F-score (6-gram), robust for morphology
chrF++    chrF with word bigrams (word_order=2), usually the best single metric
          for Czech/German
TER       sacrebleu translation edit rate (lower is better)
METEOR    NLTK implementation; English-tuned, reported for comparability with
          prior Multi30k work but treated as indicative for de/fr/cs
ROUGE-1/2/L  rouge-score, no stemming (the English Porter stemmer is not valid
          for German, French or Czech)
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

_METRIC_CACHE: Dict[str, object] = {}


# --------------------------------------------------------------------------- #
# NLTK data
# --------------------------------------------------------------------------- #
def ensure_nltk(verbose: bool = False) -> None:
    """Download the NLTK resources METEOR needs, but only if they are missing."""
    if _METRIC_CACHE.get("nltk_ready"):
        return
    import nltk

    resources = {
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab",
        "averaged_perceptron_tagger": "taggers/averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
    }
    for package, path in resources.items():
        try:
            nltk.data.find(path)          # already installed -> no download, no message
        except LookupError:
            try:
                nltk.download(package, quiet=not verbose)
            except Exception:
                pass
    _METRIC_CACHE["nltk_ready"] = True


def check_nltk_resources() -> None:
    """Raise a helpful error if the METEOR resources are missing (offline box)."""
    import nltk

    for path, package in (("corpora/wordnet", "wordnet"),
                          ("corpora/omw-1.4", "omw-1.4"),
                          ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
                          ("tokenizers/punkt", "punkt")):
        try:
            nltk.data.find(path)
        except LookupError as exc:
            raise RuntimeError(
                f"NLTK resource {package!r} is missing, so METEOR cannot be computed. "
                f"Run: python -m nltk.downloader {package}"
            ) from exc


def _sacrebleu():
    if "sacrebleu" not in _METRIC_CACHE:
        import sacrebleu

        _METRIC_CACHE["sacrebleu"] = sacrebleu
    return _METRIC_CACHE["sacrebleu"]


def _rouge_scorer():
    if "rouge" not in _METRIC_CACHE:
        from rouge_score import rouge_scorer

        _METRIC_CACHE["rouge"] = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    return _METRIC_CACHE["rouge"]


# --------------------------------------------------------------------------- #
# Corpus-level metrics
# --------------------------------------------------------------------------- #
def corpus_bleu(hyps: Sequence[str], refs: Sequence[str]) -> float:
    sacrebleu = _sacrebleu()
    if not hyps:
        return 0.0
    try:
        score = float(sacrebleu.corpus_bleu(list(hyps), [list(refs)], tokenize="none", force=True).score)
        return min(100.0, max(0.0, score))
    except Exception:
        return 0.0


def corpus_chrf(hyps: Sequence[str], refs: Sequence[str], word_order: int = 0) -> float:
    sacrebleu = _sacrebleu()
    if not hyps:
        return 0.0
    try:
        score = float(sacrebleu.corpus_chrf(list(hyps), [list(refs)], char_order=6,
                                           word_order=word_order).score)
        return min(100.0, max(0.0, score))
    except Exception:
        return 0.0


def corpus_ter(hyps: Sequence[str], refs: Sequence[str]) -> float:
    sacrebleu = _sacrebleu()
    if not hyps:
        return 100.0
    try:
        score = float(sacrebleu.corpus_ter(list(hyps), [list(refs)]).score)
        return max(0.0, score)
    except Exception:
        return 100.0


def corpus_meteor(hyps: Sequence[str], refs: Sequence[str]) -> float:
    ensure_nltk()
    check_nltk_resources()
    from nltk.translate.meteor_score import meteor_score

    scores = []
    for ref, hyp in zip(refs, hyps):
        ref_tokens = ref.split()
        hyp_tokens = hyp.split()
        if not ref_tokens or not hyp_tokens:
            scores.append(0.0)
            continue
        try:
            scores.append(float(meteor_score([ref_tokens], hyp_tokens)))
        except Exception:
            scores.append(0.0)
    return float(np.mean(scores)) if scores else 0.0


def corpus_rouge(hyps: Sequence[str], refs: Sequence[str]) -> Dict[str, float]:
    scorer = _rouge_scorer()
    r1, r2, rl = [], [], []
    for ref, hyp in zip(refs, hyps):
        if not ref.strip() or not hyp.strip():
            r1.append(0.0), r2.append(0.0), rl.append(0.0)
            continue
        try:
            s = scorer.score(ref, hyp)
            r1.append(s["rouge1"].fmeasure)
            r2.append(s["rouge2"].fmeasure)
            rl.append(s["rougeL"].fmeasure)
        except Exception:
            r1.append(0.0), r2.append(0.0), rl.append(0.0)
    return {
        "rouge1": float(np.mean(r1)) if r1 else 0.0,
        "rouge2": float(np.mean(r2)) if r2 else 0.0,
        "rougeL": float(np.mean(rl)) if rl else 0.0,
    }


# --------------------------------------------------------------------------- #
# Bootstrap confidence intervals and paired significance tests
# --------------------------------------------------------------------------- #
def bootstrap_ci(metric_fn: Callable[[Sequence[str], Sequence[str]], float],
                 hyps: Sequence[str], refs: Sequence[str], n_samples: int = 500,
                 seed: int = 12345, alpha: float = 0.05) -> Dict[str, float]:
    """Percentile bootstrap over test sentences."""
    n = len(hyps)
    if n == 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    scores = np.empty(n_samples, dtype=np.float64)
    hyp_arr = list(hyps)
    ref_arr = list(refs)
    for i in range(n_samples):
        idx = rng.integers(0, n, size=n)
        scores[i] = metric_fn([hyp_arr[j] for j in idx], [ref_arr[j] for j in idx])
    return {
        "mean": float(np.mean(scores)),
        "lo": float(np.percentile(scores, 100 * alpha / 2)),
        "hi": float(np.percentile(scores, 100 * (1 - alpha / 2))),
        "n": int(n),
    }


def paired_bootstrap(metric_fn: Callable[[Sequence[str], Sequence[str]], float],
                     hyps_a: Sequence[str], hyps_b: Sequence[str],
                     refs: Sequence[str], n_samples: int = 500, seed: int = 12345
                     ) -> Dict[str, float]:
    """Two-sided paired bootstrap test for ``metric(a) - metric(b) > 0``."""
    n = len(refs)
    if n == 0 or len(hyps_a) != len(hyps_b) or len(hyps_a) != n:
        return {"diff": 0.0, "p_value": 1.0, "n": 0}
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_samples, dtype=np.float64)
    for i in range(n_samples):
        idx = rng.integers(0, n, size=n)
        ref_s = [refs[j] for j in idx]
        a = metric_fn([hyps_a[j] for j in idx], ref_s)
        b = metric_fn([hyps_b[j] for j in idx], ref_s)
        diffs[i] = a - b
    observed = metric_fn(hyps_a, refs) - metric_fn(hyps_b, refs)
    p = 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    return {"diff": float(observed), "p_value": min(1.0, p), "n": int(n)}


# --------------------------------------------------------------------------- #
# Output statistics / error analysis helpers
# --------------------------------------------------------------------------- #
def output_statistics(hyps: Sequence[str], refs: Sequence[str]) -> Dict[str, float]:
    hyp_lens = np.array([len(h.split()) for h in hyps], dtype=np.float64)
    ref_lens = np.array([len(r.split()) for r in refs], dtype=np.float64)
    ratios = np.divide(hyp_lens, np.maximum(ref_lens, 1.0))
    empty = float(np.mean(hyp_lens == 0)) if len(hyp_lens) else 0.0
    unk = float(np.mean([h.split().count("<unk>") / max(1, len(h.split())) for h in hyps])) if hyps else 0.0

    repeated = 0
    for h in hyps:
        toks = h.split()
        grams = [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]
        if grams and len(set(grams)) < 0.7 * len(grams):
            repeated += 1
    return {
        "avg_hyp_len": float(hyp_lens.mean()) if len(hyp_lens) else 0.0,
        "avg_ref_len": float(ref_lens.mean()) if len(ref_lens) else 0.0,
        "length_ratio": float(ratios.mean()) if len(ratios) else 0.0,
        "empty_hyp_rate": empty,
        "unk_token_rate": unk,
        "degenerate_repetition_rate": repeated / max(1, len(hyps)),
    }


# --------------------------------------------------------------------------- #
# One-call evaluation bundle
# --------------------------------------------------------------------------- #
def evaluate_predictions(hyps: Sequence[str], refs: Sequence[str],
                         bootstrap: bool = True, n_boot: int = 500,
                         seed: int = 12345) -> Dict[str, object]:
    """Compute every metric plus optional bootstrap intervals."""
    hyps = list(hyps)
    refs = list(refs)
    assert len(hyps) == len(refs), f"{len(hyps)} hypotheses vs {len(refs)} references"

    result: Dict[str, object] = {
        "bleu": corpus_bleu(hyps, refs),
        "chrf": corpus_chrf(hyps, refs, word_order=0),
        "chrfpp": corpus_chrf(hyps, refs, word_order=2),
        "ter": corpus_ter(hyps, refs),
        "meteor": None,
        "rouge1": None,
        "rouge2": None,
        "rougeL": None,
    }
    warnings: List[str] = []
    try:
        result["meteor"] = corpus_meteor(hyps, refs)
    except Exception as exc:                       # missing package / offline NLTK data
        warnings.append(f"METEOR unavailable ({type(exc).__name__}: {exc}); "
                        f"run: python -m nltk.downloader wordnet omw-1.4 punkt "
                        f"averaged_perceptron_tagger")
    try:
        result.update(corpus_rouge(hyps, refs))
    except Exception as exc:                       # rouge-score not installed
        warnings.append(f"ROUGE unavailable ({type(exc).__name__}: {exc}); "
                        f"run: pip install rouge-score")

    result.update(output_statistics(hyps, refs))
    result["n_sentences"] = len(hyps)
    if warnings:
        result["warnings"] = warnings
        for message in warnings:
            print(f"  ! {message}")

    if bootstrap:
        result["bleu_ci"] = bootstrap_ci(corpus_bleu, hyps, refs, n_samples=n_boot, seed=seed)
        result["chrfpp_ci"] = bootstrap_ci(
            lambda h, r: corpus_chrf(h, r, word_order=2), hyps, refs,
            n_samples=n_boot, seed=seed + 1)
    return result
