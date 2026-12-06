# -*- coding: utf-8 -*-
"""Data pipeline.

Design notes
------------
* Tokenisation happens **once** and is cached on disk.  The original notebooks
  called spaCy inside ``Dataset.__getitem__``, i.e. twice per sentence per epoch,
  which dominated training time.
* The vocabulary is built from the *training* split only, with a deterministic
  ordering (frequency, then alphabetical) so that two runs with the same seed
  produce byte-identical vocabularies.
* ``BucketBatchSampler`` groups sentences of similar length, which cuts padding
  and makes the recurrent baselines (which are sequential) much faster.
"""
from __future__ import annotations

import hashlib
import math
import os
import pickle
import random
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from . import config as C

_TOKENIZERS: Dict[str, object] = {}


# --------------------------------------------------------------------------- #
# Tokenisation
# --------------------------------------------------------------------------- #
def get_tokenizer(spacy_lang: str):
    """Return a cached spaCy *tokenizer* for ``spacy_lang``.

    Only the tokenizer is needed, so ``spacy.blank`` is used: no statistical
    model has to be downloaded and the token boundaries are the same as for the
    corresponding ``*_core_news_sm`` pipeline.
    """
    if spacy_lang in _TOKENIZERS:
        return _TOKENIZERS[spacy_lang]
    try:
        import spacy
    except ImportError as exc:  # pragma: no cover
        raise ImportError("spaCy is required: pip install spacy") from exc

    try:
        nlp = spacy.blank(spacy_lang)
    except Exception:
        # Unknown language code: fall back to the multilingual rule-based one.
        nlp = spacy.blank("xx")
    _TOKENIZERS[spacy_lang] = nlp.tokenizer
    return nlp.tokenizer


def tokenize(text: str, tokenizer) -> List[str]:
    return [tok.text.lower() for tok in tokenizer(text)]


def _cache_key(paths: Sequence[str]) -> str:
    h = hashlib.md5()
    for p in paths:
        st = os.stat(p)
        h.update(f"{os.path.basename(p)}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:12]


def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as fh:
        lines = [ln.rstrip("\n").strip() for ln in fh]
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def tokenize_file(path: str, spacy_lang: str, cache_dir: str) -> List[List[str]]:
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, f"tok_{_cache_key([path])}_{spacy_lang}.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    tokenizer = get_tokenizer(spacy_lang)
    tokens = [tokenize(line, tokenizer) for line in read_lines(path)]
    with open(cache, "wb") as fh:
        pickle.dump(tokens, fh, protocol=4)
    return tokens


# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #
class Vocab:
    """Deterministic token <-> id mapping."""

    def __init__(self, itos: List[str]):
        self.itos = list(itos)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    @classmethod
    def build(cls, token_lists: Sequence[Sequence[str]], min_freq: int = 2,
              specials: Sequence[str] = C.SPECIALS) -> "Vocab":
        counter: Counter = Counter()
        for toks in token_lists:
            counter.update(toks)
        words = [(w, c) for w, c in counter.items() if c >= min_freq]
        # Deterministic: frequency descending, then lexicographic.
        words.sort(key=lambda wc: (-wc[1], wc[0]))
        itos = list(specials) + [w for w, _ in words]
        return cls(itos)

    # -- id helpers ------------------------------------------------------- #
    def encode(self, tokens: Sequence[str], add_sos: bool = True,
               add_eos: bool = True) -> List[int]:
        ids = [self.stoi.get(t, C.UNK) for t in tokens]
        if add_sos:
            ids = [C.SOS] + ids
        if add_eos:
            ids = ids + [C.EOS]
        return ids

    def decode(self, ids: Sequence[int], strip_specials: bool = True) -> List[str]:
        skip = {C.PAD, C.SOS, C.EOS} if strip_specials else set()
        return [self.itos[i] for i in ids if i not in skip]

    @property
    def pad_idx(self) -> int:
        return C.PAD

    @property
    def sos_idx(self) -> int:
        return C.SOS

    @property
    def eos_idx(self) -> int:
        return C.EOS

    @property
    def unk_idx(self) -> int:
        return C.UNK

    def __len__(self) -> int:
        return len(self.itos)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class ParallelDataset(Dataset):
    def __init__(self, src_ids: List[List[int]], tgt_ids: List[List[int]]):
        assert len(src_ids) == len(tgt_ids)
        self.src_ids = src_ids
        self.tgt_ids = tgt_ids

    def __len__(self) -> int:
        return len(self.src_ids)

    def __getitem__(self, i: int):
        return torch.tensor(self.src_ids[i], dtype=torch.long), \
               torch.tensor(self.tgt_ids[i], dtype=torch.long)


def make_collate(pad_src: int = C.PAD, pad_tgt: int = C.PAD):
    def collate(batch):
        srcs, tgts = zip(*batch)
        src = torch.nn.utils.rnn.pad_sequence(srcs, batch_first=True, padding_value=pad_src)
        tgt = torch.nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=pad_tgt)
        return src, tgt

    return collate


class BucketBatchSampler:
    """Batches of similar length, shuffled batch order between epochs.

    Sentences are first shuffled, then sorted *inside* a large chunk, so the
    composition of batches changes every epoch (unlike a single global sort)
    while padding stays low.
    """

    def __init__(self, lengths: Sequence[int], batch_size: int, shuffle: bool = True,
                 megabatch: int = 100, seed: int = 0):
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.megabatch = int(megabatch)
        self.seed = seed
        self.epoch = 0
        self._n = len(self.lengths)
        self._num_batches = math.ceil(self._n / self.batch_size)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self._num_batches

    def __iter__(self):
        rng = random.Random(self.seed * 100_003 + self.epoch)
        indices = list(range(self._n))
        if self.shuffle:
            rng.shuffle(indices)

        mega = max(self.batch_size, self.batch_size * self.megabatch)
        batches: List[List[int]] = []
        for start in range(0, self._n, mega):
            chunk = indices[start:start + mega]
            chunk.sort(key=lambda i: self.lengths[i])
            for b in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b:b + self.batch_size])
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)


# --------------------------------------------------------------------------- #
# High level: build everything needed by an experiment
# --------------------------------------------------------------------------- #
def _load_split(data_dir: str, split: str, src_lang: str, tgt_lang: str,
                spacy_src: str, spacy_tgt: str, cache_dir: str
                ) -> Tuple[List[List[str]], List[List[str]]]:
    src_path = os.path.join(data_dir, f"{split}.{src_lang}")
    tgt_path = os.path.join(data_dir, f"{split}.{tgt_lang}")
    for p in (src_path, tgt_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"missing data file: {p}\nRun scripts/prepare_data.py first.")
    src_tok = tokenize_file(src_path, spacy_src, cache_dir)
    tgt_tok = tokenize_file(tgt_path, spacy_tgt, cache_dir)
    if len(src_tok) != len(tgt_tok):
        n = min(len(src_tok), len(tgt_tok))
        print(f"  ! {split}: misaligned ({len(src_tok)} vs {len(tgt_tok)}), truncating to {n}")
        src_tok, tgt_tok = src_tok[:n], tgt_tok[:n]
    return src_tok, tgt_tok


def _filter_by_length(src_tok, tgt_tok, max_len: int):
    keep_src, keep_tgt, dropped = [], [], 0
    for s, t in zip(src_tok, tgt_tok):
        if not s or not t or len(s) > max_len or len(t) > max_len:
            dropped += 1
            continue
        keep_src.append(s)
        keep_tgt.append(t)
    return keep_src, keep_tgt, dropped


def _unk_rate(token_lists: Sequence[Sequence[str]], vocab: Vocab) -> float:
    total = unk = 0
    stoi = vocab.stoi
    for toks in token_lists:
        for t in toks:
            total += 1
            if t not in stoi:
                unk += 1
    return unk / max(1, total)


def build_data(cfg: Dict, verbose: bool = True) -> Dict:
    """Load, tokenise, filter, build vocabularies and return data bundles."""
    cache_dir = os.path.join(C.CACHE_ROOT, cfg["pair"])
    max_len = int(cfg["max_len"])

    bundles = {}
    for split in ("train", "val", "test"):
        src_tok, tgt_tok = _load_split(
            cfg["data_dir"], split, cfg["src_lang"], cfg["tgt_lang"],
            cfg["spacy_src"], cfg["spacy_tgt"], cache_dir,
        )
        src_tok, tgt_tok, dropped = _filter_by_length(src_tok, tgt_tok, max_len)
        bundles[split] = (src_tok, tgt_tok)
        if dropped and verbose:
            print(f"  filtered {dropped} pairs longer than {max_len} tokens from {split}")

    limit_train = int(cfg.get("limit_train") or 0)
    if limit_train > 0:
        src_tok, tgt_tok = bundles["train"]
        bundles["train"] = (src_tok[:limit_train], tgt_tok[:limit_train])
        if verbose:
            print(f"  --limit-train: using {len(bundles['train'][0])} training pairs "
                  f"(of {len(src_tok)})")

    src_vocab = Vocab.build(bundles["train"][0], min_freq=int(cfg["min_freq"]),
                            specials=cfg["special_tokens"])
    tgt_vocab = Vocab.build(bundles["train"][1], min_freq=int(cfg["min_freq"]),
                            specials=cfg["special_tokens"])

    data: Dict = {"vocabs": {"src": src_vocab, "tgt": tgt_vocab}, "splits": {}}
    for split, (src_tok, tgt_tok) in bundles.items():
        src_ids = [src_vocab.encode(s, add_sos=True, add_eos=True) for s in src_tok]
        tgt_ids = [tgt_vocab.encode(t, add_sos=True, add_eos=True) for t in tgt_tok]
        data["splits"][split] = {
            "src_ids": src_ids,
            "tgt_ids": tgt_ids,
            "src_tokens": src_tok,
            "tgt_tokens": tgt_tok,
        }

    data["stats"] = {
        "n_train": len(bundles["train"][0]),
        "n_val": len(bundles["val"][0]),
        "n_test": len(bundles["test"][0]),
        "src_vocab_size": len(src_vocab),
        "tgt_vocab_size": len(tgt_vocab),
        "unk_rate_train_src": _unk_rate(bundles["train"][0], src_vocab),
        "unk_rate_train_tgt": _unk_rate(bundles["train"][1], tgt_vocab),
        "unk_rate_test_src": _unk_rate(bundles["test"][0], src_vocab),
        "unk_rate_test_tgt": _unk_rate(bundles["test"][1], tgt_vocab),
        "avg_src_len_train": sum(len(s) for s in bundles["train"][0]) / max(1, len(bundles["train"][0])),
        "avg_tgt_len_train": sum(len(t) for t in bundles["train"][1]) / max(1, len(bundles["train"][1])),
        "max_len_filter": max_len,
        "min_freq": int(cfg["min_freq"]),
    }

    if verbose:
        st = data["stats"]
        print(f"  train/val/test: {st['n_train']}/{st['n_val']}/{st['n_test']}")
        print(f"  vocab src/tgt : {st['src_vocab_size']}/{st['tgt_vocab_size']}")
        print(f"  UNK rate      : train tgt {st['unk_rate_train_tgt']:.2%}, "
              f"test tgt {st['unk_rate_test_tgt']:.2%}")
    return data


def build_loaders(cfg: Dict, data: Dict, seed: int, epoch: int = 0) -> Dict[str, DataLoader]:
    collate = make_collate()
    bs = int(cfg["batch_size"])
    eval_bs = int(cfg["eval_batch_size"])
    nw = int(cfg["num_workers"])
    pin = torch.cuda.is_available()

    train_ds = ParallelDataset(data["splits"]["train"]["src_ids"], data["splits"]["train"]["tgt_ids"])
    val_ds = ParallelDataset(data["splits"]["val"]["src_ids"], data["splits"]["val"]["tgt_ids"])
    test_ds = ParallelDataset(data["splits"]["test"]["src_ids"], data["splits"]["test"]["tgt_ids"])

    train_lengths = [max(len(s), len(t)) for s, t in
                     zip(data["splits"]["train"]["src_ids"], data["splits"]["train"]["tgt_ids"])]
    sampler = BucketBatchSampler(train_lengths, batch_size=bs, shuffle=True, seed=seed)
    sampler.set_epoch(epoch)

    loaders = {
        "train": DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate,
                            num_workers=nw, pin_memory=pin, persistent_workers=nw > 0),
        "val": DataLoader(val_ds, batch_size=eval_bs, shuffle=False, collate_fn=collate,
                          num_workers=0, pin_memory=pin),
        "test": DataLoader(test_ds, batch_size=eval_bs, shuffle=False, collate_fn=collate,
                           num_workers=0, pin_memory=pin),
        "train_sampler": sampler,
    }
    return loaders


def save_vocab(vocab: Vocab, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for tok in vocab.itos:
            fh.write(tok.replace("\n", " ") + "\n")


def load_vocab(path: str) -> Vocab:
    return Vocab(read_lines(path))
