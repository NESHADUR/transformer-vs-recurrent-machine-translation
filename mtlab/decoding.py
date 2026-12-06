# -*- coding: utf-8 -*-
"""Decoding: greedy and beam search.

Both decoders share the incremental ``decode_init`` / ``step`` interface exposed
by every model, so the search code is architecture agnostic.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch

from . import config as C


@torch.no_grad()
def greedy_decode(model, src: torch.Tensor, max_len: int = 100,
                  sos_idx: int = C.SOS, eos_idx: int = C.EOS) -> List[List[int]]:
    """Batched greedy decoding.  Returns one id list per source sentence."""
    device = src.device
    batch = src.size(0)
    state = model.decode_init(src)
    tokens = torch.full((batch,), sos_idx, dtype=torch.long, device=device)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    outputs: List[List[int]] = [[] for _ in range(batch)]

    for _ in range(max_len):
        logits = state.step(tokens)
        tokens = logits.argmax(dim=-1)
        # Keep feeding <eos> to finished sentences so they do not disturb batch shapes.
        tokens = tokens.masked_fill(finished, eos_idx)
        for b in range(batch):
            if finished[b]:
                continue
            tok = int(tokens[b].item())
            if tok == eos_idx:
                finished[b] = True
            else:
                outputs[b].append(tok)
        if bool(finished.all()):
            break
    return outputs


@torch.no_grad()
def beam_search(model, src: torch.Tensor, max_len: int = 100, beam: int = 4,
                sos_idx: int = C.SOS, eos_idx: int = C.EOS,
                length_penalty: float = 0.6, min_len: int = 1) -> List[List[int]]:
    """Batched beam search with length normalisation.

    ``length_penalty`` is the exponent ``alpha`` in
    ``score / (len + 1) ** alpha`` used to compare hypotheses of different
    length (0.0 = raw log-probability, 1.0 = per-token average).
    """
    B = src.size(0)
    K = int(beam)
    V = int(model.tgt_vocab_size)
    device = src.device

    state = model.decode_init(src)
    if K > 1:
        state = state.expand(K)

    scores = torch.full((B * K,), float("-inf"), device=device)
    scores.view(B, K)[:, 0] = 0.0
    tokens = torch.full((B * K,), sos_idx, dtype=torch.long, device=device)

    hyps: List[List[int]] = [[] for _ in range(B * K)]
    done: List[List[tuple]] = [[] for _ in range(B)]      # (logprob, tokens)
    neg_inf = float("-inf")

    for t in range(max_len):
        logits = state.step(tokens)                                   # (B*K, V)
        logp = torch.log_softmax(logits.float(), dim=-1)
        cand = (scores.view(B, K, 1) + logp.view(B, K, V)).view(B, K * V)
        n_cand = min(2 * K, K * V)
        top_scores, top_idx = cand.topk(n_cand, dim=1)
        src_beam = torch.div(top_idx, V, rounding_mode="floor")
        tok_idx = top_idx % V

        new_src = torch.zeros((B, K), dtype=torch.long, device=device)
        new_tok = torch.full((B, K), eos_idx, dtype=torch.long, device=device)
        new_score = torch.full((B, K), neg_inf, device=device)

        src_list = src_beam.cpu().tolist()
        tok_list = tok_idx.cpu().tolist()
        score_list = top_scores.cpu().tolist()

        for b in range(B):
            filled = 0
            for j in range(n_cand):
                s = score_list[b][j]
                if s == neg_inf:
                    continue
                k_src = int(src_list[b][j])
                tok = int(tok_list[b][j])
                if tok == eos_idx:
                    if t >= min_len:
                        done[b].append((s, list(hyps[b * K + k_src])))
                    continue                      # never extend a finished hypothesis
                if filled < K:
                    new_src[b, filled] = k_src
                    new_tok[b, filled] = tok
                    new_score[b, filled] = s
                    filled += 1
            # Unfilled slots stay (-inf, <eos>) and are therefore never selected.

        flat = (new_src + torch.arange(B, device=device).view(B, 1) * K).view(-1)
        state = state.reorder(flat)

        old_hyps = hyps
        hyps = []
        flat_2d = flat.view(B, K).cpu().tolist()
        new_tok_list = new_tok.cpu().tolist()
        new_score_list = new_score.cpu().tolist()
        for b in range(B):
            for j in range(K):
                if new_score_list[b][j] == neg_inf:
                    hyps.append([])
                else:
                    hyps.append(old_hyps[int(flat_2d[b][j])] + [int(new_tok_list[b][j])])

        tokens = new_tok.view(-1)
        scores = new_score.view(-1)

    # Rank finished hypotheses (and still-live ones, if the cap was hit).
    results: List[List[int]] = []
    for b in range(B):
        candidates = list(done[b])
        for j in range(K):
            sc = float(scores[b * K + j].item())
            if sc != neg_inf:
                candidates.append((sc, hyps[b * K + j]))
        if not candidates:
            results.append([])
            continue
        best = max(candidates, key=lambda item: item[0] / ((len(item[1]) + 1) ** length_penalty))
        results.append(best[1])
    return results


def decode_batch(model, src: torch.Tensor, max_len: int, beam: int = 1) -> List[List[int]]:
    if beam and beam > 1:
        return beam_search(model, src, max_len=max_len, beam=beam)
    return greedy_decode(model, src, max_len=max_len)


@torch.no_grad()
def translate_loader(model, loader, tgt_vocab, device, max_len: int = 100,
                     beam: int = 1, limit: int = 0) -> List[str]:
    """Decode a whole dataloader (shuffle=False) into space-separated strings."""
    model.eval()
    hypotheses: List[str] = []
    for src, _ in loader:
        src = src.to(device, non_blocking=True)
        id_lists = decode_batch(model, src, max_len=max_len, beam=beam)
        hypotheses.extend(" ".join(tgt_vocab.itos[i] for i in ids) for ids in id_lists)
        if limit and len(hypotheses) >= limit:
            hypotheses = hypotheses[:limit]
            break
    return hypotheses
