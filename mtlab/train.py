# -*- coding: utf-8 -*-
"""Command line entry point: train one (pair, model, seed) experiment.

Examples
--------
    python -m mtlab.train --pair en-de --model transformer
    python -m mtlab.train --pair en-cs --model lstm_gru --epochs 25
    python -m mtlab.train --pair en-fr --model rnn_gru --resume
    python -m mtlab.train --pair en-de --model transformer --smoke
"""
from __future__ import annotations

import argparse
import os
import sys

from . import config as C
from .engine import run_experiment
from .utils import Tee, environment_info, save_json


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train one NMT model on one language pair.")
    p.add_argument("--pair", required=True, choices=C.PAIR_ORDER,
                   help="language pair, e.g. en-de")
    p.add_argument("--model", required=True, choices=C.MODEL_ORDER,
                   help="transformer | lstm_gru | rnn_gru")
    p.add_argument("--seed", type=int, default=C.TRAIN_DEFAULTS["seed"])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None, help="learning rate (recurrent models)")
    p.add_argument("--max-len", type=int, default=None,
                   help="drop sentence pairs longer than this many tokens")
    p.add_argument("--min-freq", type=int, default=None, help="vocabulary minimum frequency")
    p.add_argument("--patience", type=int, default=None, help="early-stopping patience")
    p.add_argument("--eval-subset", type=int, default=None,
                   help="decode only the first N dev sentences each epoch (0 = all)")
    p.add_argument("--test-beam", type=int, default=0,
                   help="also evaluate the test set with beam search of this width")
    p.add_argument("--limit-train", type=int, default=0,
                   help="use only the first N training pairs (0 = full data)")
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    p.add_argument("--out", default=C.RUNS_ROOT, help="root directory for run outputs")
    p.add_argument("--name", default=None, help="override the run directory name")
    p.add_argument("--resume", action="store_true", help="resume from last.pt if present")
    p.add_argument("--smoke", action="store_true",
                   help="tiny end-to-end run to verify the pipeline")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    overrides = {}
    for key, attr in (("epochs", "epochs"), ("batch_size", "batch_size"), ("lr", "lr"),
                      ("max_len", "max_len"), ("min_freq", "min_freq"),
                      ("patience", "patience"), ("eval_subset", "eval_subset")):
        value = getattr(args, attr)
        if value is not None:
            overrides[key] = value
    overrides["seed"] = args.seed
    overrides["test_beam"] = args.test_beam
    overrides["limit_train"] = args.limit_train
    if args.no_amp:
        overrides["amp"] = False

    if args.smoke:
        overrides.update({"epochs": 1, "limit_train": 256, "batch_size": 32,
                          "eval_subset": 64, "patience": 1, "test_beam": 0})
        print("[smoke] tiny run: 1 epoch, 256 training pairs, dev BLEU on 64 sentences")

    cfg = C.build_config(args.pair, args.model, **overrides)
    run_name = args.name or f"{args.model}_s{args.seed}"
    out_dir = os.path.join(args.out, args.pair, run_name)
    os.makedirs(out_dir, exist_ok=True)

    save_json(os.path.join(out_dir, "environment.json"), environment_info())

    log_path = os.path.join(out_dir, "train.log")
    tee = Tee(log_path)
    old_stdout = sys.stdout
    sys.stdout = tee
    try:
        print(f"log file: {log_path}")
        results = run_experiment(cfg, out_dir, resume=args.resume, verbose=True)
    finally:
        sys.stdout = old_stdout
        tee.close()

    print(f"\nDone. Results written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
