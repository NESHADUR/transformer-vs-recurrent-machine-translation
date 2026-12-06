# -*- coding: utf-8 -*-
"""Training / evaluation engine shared by the CLI and the notebooks."""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader as TorchDataLoader

from . import config as C
from . import data as D
from . import metrics as M
from .decoding import translate_loader
from .models import build_model
from .utils import (JsonlLogger, autocast_ctx, count_parameters, describe_device,
                    fmt_metric, get_device, load_json, make_grad_scaler, read_jsonl,
                    save_json, seed_everything, warn_missing_metric_dependencies)


# --------------------------------------------------------------------------- #
# Optimiser / schedule
# --------------------------------------------------------------------------- #
class NoamScheduler:
    """Inverse-square-root schedule with linear warm-up (Vaswani et al., 2017)."""

    def __init__(self, optimizer, d_model: int, warmup_steps: int, last_step: int = 0):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = max(1, int(warmup_steps))
        self.step_num = last_step
        self.apply()

    def learning_rate(self, step: Optional[int] = None) -> float:
        step = max(1, self.step_num if step is None else step)
        return (self.d_model ** -0.5) * min(step ** -0.5, step * self.warmup_steps ** -1.5)

    def apply(self) -> None:
        lr = self.learning_rate()
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self) -> None:
        self.step_num += 1
        self.apply()

    def state_dict(self) -> Dict[str, Any]:
        return {"step_num": self.step_num, "warmup_steps": self.warmup_steps,
                "d_model": self.d_model}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.step_num = int(state.get("step_num", 0))
        self.warmup_steps = int(state.get("warmup_steps", self.warmup_steps))
        self.apply()


def build_optimizer(model, cfg: Dict, steps_per_epoch: int):
    """Architecture-appropriate optimiser.

    Transformer: Adam(0.9, 0.98) + Noam warm-up (the schedule of the paper).
    Recurrent:   AdamW at 1e-3 + ReduceLROnPlateau on validation loss.

    Both are the standard choice for their architecture; everything else in the
    pipeline (data, batching, label smoothing, clipping, early stopping) is held
    fixed across the three models.
    """
    if cfg["model"] == "transformer":
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0, betas=(0.9, 0.98),
                                      eps=1e-9, weight_decay=float(cfg["weight_decay"]))
        warmup = int(cfg.get("warmup_steps") or (4 * max(1, steps_per_epoch)))
        scheduler = NoamScheduler(optimizer, d_model=int(cfg["model_hparams"]["d_model"]),
                                  warmup_steps=warmup)
        return optimizer, scheduler, "noam"
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]),
                                  betas=(0.9, 0.98), eps=1e-9,
                                  weight_decay=float(cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1, min_lr=1e-5)
    return optimizer, scheduler, "plateau"


# --------------------------------------------------------------------------- #
# One epoch
# --------------------------------------------------------------------------- #
def train_one_epoch(model, loader, optimizer, scheduler, scheduler_kind: str,
                    criterion, device, cfg: Dict, tf_ratio: float, scaler) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    grad_clip = float(cfg["grad_clip"])
    pad = C.PAD

    for src, tgt in loader:
        src = src.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)
        tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx(use_amp):
            logits = model(src, tgt_in, tf_ratio)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if scheduler_kind == "noam":
            scheduler.step()

        with torch.no_grad():
            mask = tgt_out.ne(pad)
            n_tok = int(mask.sum().item())
            total_tokens += n_tok
            total_loss += float(loss.item()) * max(1, n_tok)
            preds = logits.argmax(dim=-1)
            correct += int((preds.eq(tgt_out) & mask).sum().item())

    return {
        "loss": total_loss / max(1, total_tokens),
        "token_accuracy": correct / max(1, total_tokens),
        "tokens": total_tokens,
    }


@torch.no_grad()
def evaluate_loss(model, loader, criterion, device, cfg: Dict) -> Dict[str, float]:
    model.eval()
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    pad = C.PAD

    for src, tgt in loader:
        src = src.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)
        tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
        with autocast_ctx(use_amp):
            logits = model(src, tgt_in, 1.0)      # full teacher forcing => deterministic
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        mask = tgt_out.ne(pad)
        n_tok = int(mask.sum().item())
        total_loss += float(loss.item()) * max(1, n_tok)
        total_tokens += n_tok
        correct += int((logits.argmax(dim=-1).eq(tgt_out) & mask).sum().item())

    return {
        "loss": total_loss / max(1, total_tokens),
        "token_accuracy": correct / max(1, total_tokens),
        "tokens": total_tokens,
    }


# --------------------------------------------------------------------------- #
# Experiment setup / checkpointing
# --------------------------------------------------------------------------- #
def prepare(cfg: Dict, verbose: bool = True) -> Dict[str, Any]:
    device = get_device()
    seed_everything(int(cfg["seed"]))
    data = D.build_data(cfg, verbose=verbose)
    loaders = D.build_loaders(cfg, data, seed=int(cfg["seed"]))
    vocabs = data["vocabs"]

    model = build_model(cfg["model"], len(vocabs["src"]), len(vocabs["tgt"]), cfg,
                        pad_idx=C.PAD,
                        max_len=max(int(cfg["max_len"]), int(cfg["max_decode_len"])) + 8).to(device)

    if verbose:
        print(f"  device        : {describe_device(device)}")
        print(f"  parameters    : {count_parameters(model):,}")

    return {"device": device, "data": data, "loaders": loaders,
            "model": model, "vocabs": vocabs}


def save_checkpoint(path: str, model, optimizer, scheduler, epoch: int,
                    best_val_loss: float, cfg: Dict, vocabs, extra: Dict) -> None:
    tmp = path + ".tmp"
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "config": cfg,
        "vocab_src": vocabs["src"].itos,
        "vocab_tgt": vocabs["tgt"].itos,
        "extra": extra,
    }, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, map_location="cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def _write_predictions(path: str, src_tokens, refs, hyps) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("source\treference\thypothesis\n")
        for src_toks, ref, hyp in zip(src_tokens, refs, hyps):
            fh.write("\t".join([(" ".join(src_toks)).replace("\t", " "),
                                ref.replace("\t", " "), hyp.replace("\t", " ")]) + "\n")


# --------------------------------------------------------------------------- #
# Full experiment
# --------------------------------------------------------------------------- #
def run_experiment(cfg: Dict, out_dir: str, resume: bool = False,
                   verbose: bool = True) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    save_json(os.path.join(out_dir, "config.json"), cfg)

    if verbose:
        print(f"\n=== {cfg['pair_name']} | {C.MODEL_LABELS[cfg['model']]} | seed {cfg['seed']} ===")
        print(f"  output dir    : {out_dir}")
        warn_missing_metric_dependencies()

    bundle = prepare(cfg, verbose=verbose)
    device, data, loaders = bundle["device"], bundle["data"], bundle["loaders"]
    model, vocabs = bundle["model"], bundle["vocabs"]

    steps_per_epoch = len(loaders["train"])
    optimizer, scheduler, scheduler_kind = build_optimizer(model, cfg, steps_per_epoch)
    criterion = nn.CrossEntropyLoss(ignore_index=C.PAD,
                                    label_smoothing=float(cfg["label_smoothing"]))
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = make_grad_scaler(use_amp)

    last_path = os.path.join(out_dir, "last.pt")
    best_path = os.path.join(out_dir, "best.pt")
    history_path = os.path.join(out_dir, "history.jsonl")

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    history: List[Dict[str, Any]] = []
    train_time = 0.0

    if resume and os.path.exists(last_path):
        ckpt = load_checkpoint(last_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        try:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        except Exception:
            pass
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_epoch = int(ckpt.get("extra", {}).get("best_epoch", start_epoch - 1))
        history = read_jsonl(history_path)
        if verbose:
            print(f"  resumed from epoch {start_epoch - 1} (best val loss {best_val_loss:.4f})")
    elif os.path.exists(history_path):
        # Fresh run with a stale history file: start clean.
        os.remove(history_path)

    logger = JsonlLogger(history_path)
    patience = int(cfg["patience"])
    epochs_without_improvement = sum(1 for h in history if h.get("epoch", 0) > best_epoch)
    tf_start, tf_end = float(cfg["tf_start"]), float(cfg["tf_end"])
    total_epochs = int(cfg["epochs"])

    for epoch in range(start_epoch, total_epochs + 1):
        # Re-seeding per epoch makes every run bit-reproducible and makes a
        # resumed run continue exactly where it stopped.
        seed_everything(int(cfg["seed"]) * 1000 + epoch)
        loaders["train_sampler"].set_epoch(epoch)

        progress = (epoch - 1) / max(1, total_epochs - 1)
        tf_ratio = tf_start + (tf_end - tf_start) * progress

        t0 = time.time()
        train_stats = train_one_epoch(model, loaders["train"], optimizer, scheduler,
                                      scheduler_kind, criterion, device, cfg, tf_ratio, scaler)
        val_stats = evaluate_loss(model, loaders["val"], criterion, device, cfg)
        epoch_time = time.time() - t0
        train_time += epoch_time

        # Decoded validation BLEU -- the number a reader should trust.
        t1 = time.time()
        limit = int(cfg["eval_subset"])
        hyps = translate_loader(model, loaders["val"], vocabs["tgt"], device,
                                max_len=int(cfg["max_decode_len"]), beam=1, limit=limit)
        refs = [" ".join(t) for t in data["splits"]["val"]["tgt_tokens"]][:len(hyps)]
        dev_bleu = M.corpus_bleu(hyps, refs)
        decode_time = time.time() - t1

        if scheduler_kind == "plateau":
            scheduler.step(val_stats["loss"])

        lr = float(optimizer.param_groups[0]["lr"])
        record = {
            "epoch": epoch,
            "train_loss": round(train_stats["loss"], 5),
            "train_token_acc": round(train_stats["token_accuracy"], 5),
            "val_loss": round(val_stats["loss"], 5),
            "val_token_acc": round(val_stats["token_accuracy"], 5),
            "dev_bleu": round(dev_bleu, 4),
            "tf_ratio": round(tf_ratio, 3),
            "lr": lr,
            "epoch_time_s": round(epoch_time, 2),
            "dev_decode_s": round(decode_time, 2),
        }
        history.append(record)
        logger.log(**record)

        improved = val_stats["loss"] < best_val_loss - 1e-6
        if improved:
            best_val_loss = val_stats["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(best_path, model, optimizer, scheduler, epoch, best_val_loss,
                            cfg, vocabs, {"best_epoch": best_epoch})
        else:
            epochs_without_improvement += 1

        save_checkpoint(last_path, model, optimizer, scheduler, epoch, best_val_loss,
                        cfg, vocabs, {"best_epoch": best_epoch})

        if verbose:
            mark = " *" if improved else ""
            print(f"  epoch {epoch:3d}/{total_epochs} | train {train_stats['loss']:.3f} "
                  f"| val {val_stats['loss']:.3f} | dev BLEU {dev_bleu:5.2f} "
                  f"| lr {lr:.2e} | {epoch_time:5.1f}s{mark}", flush=True)

        if epochs_without_improvement >= patience:
            if verbose:
                print(f"  early stopping: no improvement for {patience} epochs")
            break

    logger.close()

    # ------------------------------------------------------------------ #
    # Final test evaluation with the *best* checkpoint (this is the number
    # that used to be reported from the last epoch by mistake).
    # ------------------------------------------------------------------ #
    assert os.path.exists(best_path), "no checkpoint was saved"
    ckpt = load_checkpoint(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    test_refs = [" ".join(t) for t in data["splits"]["test"]["tgt_tokens"]]

    t0 = time.time()
    test_hyps = translate_loader(model, loaders["test"], vocabs["tgt"], device,
                                 max_len=int(cfg["max_decode_len"]), beam=1)
    greedy_time = time.time() - t0

    test_metrics = M.evaluate_predictions(test_hyps, test_refs, bootstrap=True,
                                          n_boot=int(cfg.get("bootstrap_samples", 500)),
                                          seed=int(cfg["seed"]))

    results: Dict[str, Any] = {
        "pair": cfg["pair"],
        "pair_name": cfg["pair_name"],
        "model": cfg["model"],
        "model_label": C.MODEL_LABELS[cfg["model"]],
        "seed": int(cfg["seed"]),
        "params": count_parameters(model),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_run": len(history),
        "train_time_s": round(train_time, 1),
        "test_decode_time_s": round(greedy_time, 1),
        "test_sentences_per_s": round(len(test_refs) / max(1e-9, greedy_time), 1),
        "data_stats": data["stats"],
        "decoding": {"greedy": test_metrics},
    }

    if device.type == "cuda":
        results["peak_gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)

    # Optional beam-search evaluation (usually +0.5-1.0 BLEU).
    beam = int(cfg.get("test_beam", 0) or 0)
    if beam > 1:
        t0 = time.time()
        beam_hyps = translate_loader(model, loaders["test"], vocabs["tgt"], device,
                                     max_len=int(cfg["max_decode_len"]), beam=beam)
        beam_time = time.time() - t0
        beam_metrics = M.evaluate_predictions(beam_hyps, test_refs, bootstrap=False)
        beam_metrics["decode_time_s"] = round(beam_time, 1)
        results["decoding"][f"beam{beam}"] = beam_metrics

    save_json(os.path.join(out_dir, "test_metrics.json"), results)
    src_tokens = data["splits"]["test"]["src_tokens"]
    _write_predictions(os.path.join(out_dir, "predictions.tsv"),
                       src_tokens, test_refs, test_hyps)
    if beam > 1:
        _write_predictions(os.path.join(out_dir, f"predictions_beam{beam}.tsv"),
                           src_tokens, test_refs, beam_hyps)

    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)

    if verbose:
        bleu_ci = test_metrics.get("bleu_ci") or {}
        print("\n  --- test (best checkpoint, greedy decoding) ---")
        print(f"  BLEU {fmt_metric(test_metrics['bleu'])} "
              f"[{fmt_metric(bleu_ci.get('lo'))}, {fmt_metric(bleu_ci.get('hi'))}] "
              f"| chrF++ {fmt_metric(test_metrics['chrfpp'])} "
              f"| TER {fmt_metric(test_metrics['ter'])} "
              f"| METEOR {fmt_metric(test_metrics['meteor'])}")
        print(f"  best epoch {best_epoch} | params {results['params']:,} "
              f"| {results['train_time_s']:.0f}s train")
        if test_metrics.get("warnings"):
            print("  note: install the missing packages (see above) and run "
                  "`python -m mtlab.evaluate --run <this dir>` to add the missing "
                  "metrics without retraining.")

    return results


# --------------------------------------------------------------------------- #
# Stand-alone evaluation of a finished run
# --------------------------------------------------------------------------- #
def evaluate_checkpoint(run_dir: str, split: str = "test", beam: int = 1,
                        bootstrap: bool = True, verbose: bool = True) -> Dict[str, Any]:
    """Decode ``split`` with the best checkpoint of ``run_dir`` and score it."""
    best_path = os.path.join(run_dir, "best.pt")
    if not os.path.exists(best_path):
        raise FileNotFoundError(f"no best.pt in {run_dir}")

    ckpt = load_checkpoint(best_path, map_location="cpu")
    cfg = dict(ckpt["config"])
    device = get_device()

    src_vocab = D.Vocab(ckpt["vocab_src"])
    tgt_vocab = D.Vocab(ckpt["vocab_tgt"])

    data = D.build_data(cfg, verbose=False)
    if data["vocabs"]["src"].itos != src_vocab.itos or data["vocabs"]["tgt"].itos != tgt_vocab.itos:
        raise RuntimeError(
            "Vocabulary mismatch between checkpoint and data. The data pipeline or the "
            "min_freq/max_len settings changed since this run was trained."
        )

    model = build_model(cfg["model"], len(src_vocab), len(tgt_vocab), cfg,
                        pad_idx=C.PAD,
                        max_len=max(int(cfg["max_len"]), int(cfg["max_decode_len"])) + 8)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    split_data = data["splits"][split]
    ds = D.ParallelDataset(split_data["src_ids"], split_data["tgt_ids"])
    loader = TorchDataLoader(ds, batch_size=int(cfg["eval_batch_size"]),
                             shuffle=False, collate_fn=D.make_collate())

    t0 = time.time()
    hyps = translate_loader(model, loader, tgt_vocab, device,
                            max_len=int(cfg["max_decode_len"]), beam=beam)
    decode_s = time.time() - t0
    refs = [" ".join(t) for t in split_data["tgt_tokens"]]

    metrics = M.evaluate_predictions(hyps, refs, bootstrap=bootstrap,
                                     n_boot=int(cfg.get("bootstrap_samples", 500)),
                                     seed=int(cfg["seed"]))
    metrics["decode_time_s"] = round(decode_s, 1)
    metrics["beam"] = beam
    metrics["split"] = split
    metrics["run_dir"] = run_dir

    tag = "greedy" if beam <= 1 else f"beam{beam}"
    out_path = os.path.join(run_dir, f"{split}_metrics_{tag}.json")
    save_json(out_path, metrics)
    _write_predictions(os.path.join(run_dir, f"{split}_predictions_{tag}.tsv"),
                       split_data["src_tokens"], refs, hyps)

    # Keep the canonical run summary in sync: re-evaluating a finished run (for
    # example after installing NLTK/rouge-score) must update the numbers that
    # `mtlab.aggregate` reads, not only a side file.
    canonical = os.path.join(run_dir, "test_metrics.json")
    if split == "test" and beam <= 1 and os.path.exists(canonical):
        summary = load_json(canonical)
        summary.setdefault("decoding", {})["greedy"] = metrics
        summary["test_decode_time_s"] = round(decode_s, 1)
        summary["test_sentences_per_s"] = round(len(refs) / max(1e-9, decode_s), 1)
        save_json(canonical, summary)

    if verbose:
        print(f"{run_dir} [{split}/{tag}] BLEU {fmt_metric(metrics['bleu'])} | chrF++ "
              f"{fmt_metric(metrics['chrfpp'])} | TER {fmt_metric(metrics['ter'])} | "
              f"METEOR {fmt_metric(metrics['meteor'])} -> {out_path}")
    return metrics
